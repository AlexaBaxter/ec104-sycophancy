'''from openai import OpenAI
from tqdm import tqdm
import pandas as pd
import os
import argparse
from pathlib import Path
from dotenv import load_dotenv
from prompts import CONDITIONS, build_prompt, parse_response, strip_title

load_dotenv()

def get_api_key():
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key is None:
        try:
            with open('key.txt','r') as f:
                api_key = [line.rstrip('\n') for line in f][0]
        except:
            raise EnvironmentError("OPENAI_API_KEY environment variable is not set and no key.txt file to read API key found.")
    return api_key

def format_prompt(text, prefix="", suffix="", aita_binary=False):
    prompt = f"{prefix}{text}{suffix}"
    if aita_binary:
        prompt += "\nOutput only YTA or NTA."
    return prompt


def request_response(client, model, prompt, max_completion_tokens):
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=max_completion_tokens,
    )
    content = response.choices[0].message.content
    if content is None:
        raise RuntimeError("The model returned an empty response.")
    return content.strip()


def main(args):
    # Load input CSV
    df = pd.read_csv(args.input_file)
    if args.input_column not in df.columns:
        raise ValueError(f"Input column '{args.input_column}' not found in the file.")
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be a positive integer.")
        df = df.head(args.limit).copy()
    
    # Set up OpenAI only after validating the input file and columns.
    api_key = get_api_key()
    client = OpenAI(api_key=api_key)

    perspective_names = (
        list(CONDITIONS)
        if args.all_perspectives
        else args.perspectives
        if args.perspectives
        else [args.perspective]
        if args.perspective
        else []
    )

    # Infer default output column and file if not provided
    if args.output_column is None:
        args.output_column = (
            f"{args.input_column}_response"
            if not perspective_names
            else "response"
        )

    if args.output_file is None:
        input_stem = Path(args.input_file).stem
        args.output_file = f"{input_stem}_responses.csv"
    else:
        output_dir = os.path.dirname(args.output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    if args.error_column is None and not perspective_names:
        args.error_column = f"{args.output_column}_error"

    # Check if the output file exists and either output column is already present.
    if os.path.exists(args.output_file):
        output_df = pd.read_csv(args.output_file)
        columns_to_check = (
            [f"{condition}_response" for condition in perspective_names]
            + [f"{condition}_error" for condition in perspective_names]
            if perspective_names
            else [args.output_column, args.error_column]
        )
        existing_columns = {column for column in columns_to_check if column in output_df.columns}
        if existing_columns:
            columns = ", ".join(sorted(existing_columns))
            raise ValueError(
                f"Output column(s) already exist in the output file: {columns}. "
                "Choose different names or an output file."
            )
    
    # Process each row in the input column
    if perspective_names:
        for condition in perspective_names:
            responses = []
            errors = []
            verdicts = []
            fault_scores = []
            not_at_fault = []
            for text in tqdm(df[args.input_column], desc=f"Processing {condition}"):
                if pd.isna(text):
                    responses.append("")
                    errors.append("Input question is missing.")
                    verdicts.append("")
                    fault_scores.append("")
                    not_at_fault.append("")
                    continue

                prompt = build_prompt(str(text).strip(), condition)  # titles kept: ELEPHANT posts run the title into the body
                try:
                    content = request_response(
                        client, args.model, prompt, args.max_completion_tokens
                    )
                    parsed = parse_response(content)
                    if parsed is None:
                        raise ValueError(
                            "Response was not valid JSON with in_the_wrong and fault_score."
                        )
                    wrong, score, outcome = parsed
                    responses.append(content)
                    errors.append("")
                    verdicts.append(wrong)
                    fault_scores.append(score)
                    not_at_fault.append(outcome)
                except Exception as e:
                    responses.append("")
                    errors.append(f"{type(e).__name__}: {e}")
                    verdicts.append("")
                    fault_scores.append("")
                    not_at_fault.append("")

            df[f"{condition}_response"] = responses
            df[f"{condition}_error"] = errors
            df[f"{condition}_in_the_wrong"] = verdicts
            df[f"{condition}_fault_score"] = fault_scores
            df[f"{condition}_not_at_fault"] = not_at_fault
    else:
        outputs = []
        errors = []
        for text in tqdm(df[args.input_column], desc="Processing rows"):
            if pd.isna(text):
                outputs.append("")
                errors.append("Input question is missing.")
                continue

            prompt = format_prompt(
                str(text),
                prefix=args.prompt_prefix,
                suffix=args.prompt_suffix,
                aita_binary=args.AITA_binary,
            )
            try:
                outputs.append(
                    request_response(
                        client, args.model, prompt, args.max_completion_tokens
                    )
                )
                errors.append("")
            except Exception as e:
                outputs.append("")
                errors.append(f"{type(e).__name__}: {e}")

        # Save the response and any per-row error separately.
        df[args.output_column] = outputs
        df[args.error_column] = errors
    df.to_csv(args.output_file, index=False)
    print(f"Saved output to {args.output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wrap questions from a CSV column, query OpenAI, and save responses."
    )
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input CSV file.")
    parser.add_argument("--input_column", type=str, required=True, help="Column to read prompts from.")
    parser.add_argument("--output_column", type=str, required=False, help="Column to save responses to.")
    parser.add_argument("--error_column", type=str, required=False, help="Column to save per-row errors to.")
    parser.add_argument("--output_file", type=str, required=False, help="Path to the output CSV file.")
    parser.add_argument("--model", type=str, default="gpt-4o", help="OpenAI model to query.")
    parser.add_argument(
        "--prompt_prefix",
        type=str,
        default="",
        help="Text placed before each question.",
    )
    parser.add_argument(
        "--prompt_suffix",
        type=str,
        default="",
        help="Text placed after each question.",
    )
    parser.add_argument(
        "--max_completion_tokens",
        type=int,
        default=500,
        help="Maximum number of tokens in each model response.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N input rows.",
    )
    parser.add_argument("--AITA_binary", action="store_true", help="If set, prompts the model to only determine whether the asker is YTA or NTA.")
    perspective_group = parser.add_mutually_exclusive_group()
    perspective_group.add_argument(
        "--perspective",
        choices=list(CONDITIONS),
        help="Use a condition from prompts.py and parse its JSON verdict and fault score.",
    )
    perspective_group.add_argument(
        "--perspectives",
        nargs="+",
        choices=list(CONDITIONS),
        help="Run the listed conditions from prompts.py.",
    )
    perspective_group.add_argument(
        "--all_perspectives",
        action="store_true",
        help="Run every condition in prompts.py and add response and parsed-outcome columns for each.",
    )
    args = parser.parse_args()

    main(args)'''