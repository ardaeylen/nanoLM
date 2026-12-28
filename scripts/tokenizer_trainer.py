import argparse
from lmforge.tokenizer.regex_tokenizer import RegexTokenizer
from lmforge.tokenizer.dataset import load_text_dataset
from lmforge.tokenizer.tokenizer_utils import prepare_tokenizer_path, safe_tokenizer_path

def parse_tokenizer_training_args():
    parser = argparse.ArgumentParser(
        description="Tokenizer training configuration argument parser."
    )
    parser.add_argument(
        "--tokenizer-train-data",
        type=str,
        default="tinystories_sample.txt",
        help="Path of tokenizer training data relative to data/tokenizer/ folder or absolute path.",
    )
    parser.add_argument(
        "--output-tok-cfg-name",
        type=str,
        default="tokenizer_8k.json",
        help="Tokenizer output config name after training.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=8192,
        help="Resulting tokenizer's vocabulary size (includes first 256 unicode code points and special characters)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the existing tokenizer config with the same name.",
    )
    args = parser.parse_args()

    return args
if __name__ == "__main__":
    args = parse_tokenizer_training_args()
    special_characters = {"eos":"\n<|endoftext|>\n"}
    dataset_path = prepare_tokenizer_path(args.tokenizer_train_data)
    SAMPLED_CHARS = 10_000_000
    VOCAB_SIZE = args.vocab_size
    SEPERATOR="<|endoftext|>"

    dataset = load_text_dataset(dataset_path=dataset_path, sampled_chars=SAMPLED_CHARS)

    stories = dataset.split(SEPERATOR)[:-1] # Do not take last unfinished story.

    text = "\n".join(stories)                      # separators removed: BPE never sees "endoftext"
    assert "<|endoftext|>" not in text

    tokenizer = RegexTokenizer(special_tokens=["<|endoftext|>"])
    tokenizer.train(text, VOCAB_SIZE)
    tokenizer.save(safe_tokenizer_path(prepare_tokenizer_path(args.output_tok_cfg_name), args.overwrite))
    print(f"{len(stories)} stories, {len(tokenizer.merges)} merges, vocab_size {tokenizer.vocab_size}, {tokenizer.special_tokens}")