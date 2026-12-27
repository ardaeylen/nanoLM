import torch
from .training_utils import save_checkpoint
from tqdm import tqdm
def get_batch(split, train_set, validation_set, context_length, batch_size):
    data = train_set if split == "train" else validation_set
    starting_idxes_batch = torch.randint(len(data) - context_length, (batch_size,))
    x = torch.stack(
        [
            torch.tensor(
                data[starting_idx : starting_idx + context_length], dtype=torch.long
            )
            for starting_idx in starting_idxes_batch
        ]
    )
    y = torch.stack(
        [
            torch.tensor(
                data[starting_idx + 1 : starting_idx + context_length + 1],
                dtype=torch.long,
            )
            for starting_idx in starting_idxes_batch
        ]
    )
    return x, y

@torch.no_grad()
def evaluate_both_sets(
    model,
    train_set,
    validation_set,
    config
):
    out = {}
    model.eval()
    for split in ["train", "test"]:
        losses = torch.zeros(config.eval_iter_per_split)
        for iter in range(config.eval_iter_per_split):
            x, y = get_batch(
                split, train_set, validation_set, config.max_context_len, config.batch_size
            )
            x = x.to(config.device)
            y = y.to(config.device)
            _, loss, _ = model(x, y)
            losses[iter] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

def train(model, train_set, validation_set, config, model_saving_path):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    min_valid_loss = float("inf")
    for epoch in tqdm(range(config.epochs)):

        if epoch % config.eval_freq == 0:
            losses = evaluate_both_sets(
                model,
                train_set,
                validation_set,
                config
            )
            print(f"Train loss {losses['train']} Test loss: {losses['test']}")
            if losses["test"] < min_valid_loss:
                save_checkpoint(model, model_saving_path, "model.pth")
                min_valid_loss = losses["test"]
        x, y = get_batch(
            "train", train_set, validation_set, config.max_context_len, config.batch_size
        )
        x = x.to(config.device)
        y = y.to(config.device)

        _, loss, _ = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()