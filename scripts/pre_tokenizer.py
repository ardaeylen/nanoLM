import numpy as np
from lmforge.tokenizer.regex_tokenizer import RegexTokenizer
from lmforge.tokenizer.dataset import pretokenize
from lmforge.tokenizer.tokenizer_utils import prepare_tokenizer_path, define_pretok_data_name
import argparse

def parse_pretok_arguments():
    parser = argparse.ArgumentParser(
        description="Before training pretokenization argument parser."
    )
    parser.add_argument(
        "--tokenizer-config-path",
        type=str,
        default="tokenizer_8k.json",
        help="Path of tokenizer config relative to data/tokenizer/ folder or absolute path.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="tinystories_sample.txt",
        help="Path of the data to pre tokenize before training relative to data/tokenizer/ folder or absolute path.",
    )
    parser.add_argument(
        "--output-data-name",
        type=str,
        default="tinystories_8k.bin",
        help="Name of the data pretokenized.",
    )
    args = parser.parse_args()

    return args

if __name__ == "__main__":
    args = parse_pretok_arguments()
    tokenizer = RegexTokenizer.load(prepare_tokenizer_path(args.tokenizer_config_path))
    output_data_name = prepare_tokenizer_path(define_pretok_data_name(args.output_data_name if args.output_data_name else args.data_path))
    pretokenize(tokenizer, prepare_tokenizer_path(args.data_path), output_data_name)

    data = np.memmap(output_data_name, dtype=np.uint16, mode="r")
    eot_id = tokenizer.special_tokens["<|endoftext|>"]
    print(f"{len(data):,} tokens, max id {data.max()}, {(data == eot_id).sum():,} EOTs (expect 2,119,719)")
    print(tokenizer.decode(data[:200].tolist()))