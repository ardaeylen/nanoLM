import torch
import torch.nn.functional as F
from request import InferRequest, SamplingParams

# Seeded rows draw a full vocab-width E so that each generator advances by the same amount every step,
# independent of batch mates (max_top_k depends on the whole batch). Only the first max_top_k columns are used.
def multinomial(probs: torch.Tensor, vocab_size: int, requests: list[InferRequest]):
    B, top_k_bound = probs.shape
    distributions = torch.empty((B, vocab_size), dtype = probs.dtype, device = probs.device).exponential_(generator=None)
    for idx, request in enumerate(requests):
        if request.randomness_generator is not None:
            distributions[idx] = torch.empty((1, vocab_size), dtype=probs.dtype, device=probs.device).exponential_(generator=request.randomness_generator)
    return (probs / distributions[:, :top_k_bound]).argmax(dim = 1, keepdim=True)


def set_randomness_per_request(device: torch.device, request_list: list[InferRequest]):
    for request in request_list:
        if request.seed is not None and request.randomness_generator is None:
            request.randomness_generator = torch.Generator(device=device).manual_seed(request.seed)

def sample(logits: torch.Tensor, requests: list[InferRequest]) -> torch.Tensor:
    """
    Takes a batch of model output logits and samples according to the SamplingParams defined in InferRequest.
    
    args: 
        logits: Model output logits (B, vocab_size)
        requests: InferenceRequest
    out:
        Outputs per request token index according to the vocabulary.
    """
    temps = [request.sampling_params.temperature for request in requests]
    if all([temp == 0 for temp in temps]):
        return logits.argmax(dim = 1, keepdim=True)

    top_ks = [request.sampling_params.top_k for request in requests]
    top_ps = [request.sampling_params.top_p for request in requests]
    B, vocab_size = logits.shape
    set_randomness_per_request(logits.device, requests)

    # Filter out the exceeding/non used with -1 top_k values and replace them with at most vocab size token ids.
    top_ks = [vocab_size if top_k > vocab_size or top_k == -1 else top_k for top_k in top_ks]
    max_top_k = max(top_ks)

    # Determine greedy samples for the future not to multinomial sample on them.
    greedy_decode_samples = (torch.tensor(temps).view(B, 1) == 0.0).to(logits.device)   
    # To protect greedy samples from divison by zero.
    temps = [1.0 if temp == 0.0 else temp for temp in temps]
    # Convert the sampling parameters into Tensor objects.
    batch_temps = torch.tensor(temps, device=logits.device).view(B ,1)
    batch_top_k = torch.tensor(top_ks, device=logits.device).view(B, 1)
    batch_top_p = torch.tensor(top_ps, device=logits.device).view(B, 1)

    # Apply temperature
    probs = F.softmax(logits / batch_temps, dim = 1)
    # To prevent sorting all the vocab sized probabilities at once if there are multiple top_k parameter
    # on the requests
    probs, indices_batch = torch.topk(probs, k=max_top_k, dim = 1)
    # Inverse filter on top-k elements: (B ,1) <-> (1, max_top_k) comparison leads to broadcasting and results (B, max_top_k)
    # boolean table where top-k elements zeroed out (False) and remaining elements for a request will be 
    # chosen to get 0 probability for them to be eliminated.
    top_k_drop_mask = batch_top_k <= torch.arange(0, max_top_k, device=logits.device)
    # Apply top-k mask and normalize remaining probabilities.
    probs = probs.masked_fill_(top_k_drop_mask, 0.0)
    # Normalize remainini probabilities.
    probs = probs / probs.sum(dim = 1, keepdim=True)
    # Apply top-p mask on top-k reduced and normalized probabilities.
    probs_cumsum = torch.cumsum(probs, dim = 1)
    # Subtracting probabilities from their cumulative summed values for a request leaves shifted cumulative sum
    # values that can help identify the first top-p crossing value among the probabilities.
    top_p_drop_mask = (probs_cumsum - probs) > batch_top_p
    
    filtered_probs = probs.masked_fill_(top_p_drop_mask, 0.0)
    local_idx = torch.where(greedy_decode_samples, filtered_probs.argmax(dim = 1, keepdim=True), multinomial(filtered_probs, vocab_size, requests))
    next_token_ids = indices_batch.gather(dim = 1, index = local_idx)
    return next_token_ids


if __name__ == "__main__":
    logits = torch.randn((5, 12))
    req_list = [InferRequest("1", [1, 2, 3], sampling_params=SamplingParams(top_p= 0.82, top_k=10, temperature=1.5)),
                InferRequest("2", [1, 2, 3], sampling_params=SamplingParams(top_p= 0.60, top_k=8, temperature= 0.0)),
                InferRequest("3", [1, 2, 3], sampling_params=SamplingParams(top_p= 0.72, top_k=4, temperature=0.2)),
                InferRequest("4", [1, 2, 3], sampling_params=SamplingParams(top_p= 0.82, top_k=12, temperature=1.99)),
                InferRequest("5", [1, 2, 3], sampling_params=SamplingParams(top_p= 0.82, top_k=1))]
    next_tok_ids = sample(logits, req_list)