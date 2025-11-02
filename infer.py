#!/usr/bin/env python3
"""
Non-interactive inference CLI for testing compiled GEPA programs.

Usage:
    # Test with a single input text
    uv run python infer.py --program path/to/optimized_program.json --schema event --text "Meeting tomorrow at 2pm"
    
    # Test with piped input
    echo "Meeting tomorrow at 2pm" | uv run python infer.py --program path/to/optimized_program.json --schema event
    
    # Test with an example JSON file
    uv run python infer.py --program path/to/optimized_program.json --schema event --example examples/event/conference.json
    
    # Test with all examples from a set
    uv run python infer.py --program path/to/optimized_program.json --schema event --example-set event
    
    # Batch test with JSONL input file
    uv run python infer.py --program path/to/optimized_program.json --schema event --batch inputs.jsonl
    
    # Batch test with piped JSONL
    cat inputs.jsonl | uv run python infer.py --program path/to/optimized_program.json --schema event --batch -
"""

import argparse
import json
import os
import sys
from pathlib import Path

import dspy
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from dotenv import load_dotenv

from metrics import precision_recall_metric

console = Console()
load_dotenv()

# Base paths - configurable via environment variables
# Default to repo directories if not set
_repo_root = Path(__file__).parent
SCHEMAS_DIR = Path(os.getenv("XTR_SCHEMAS_DIR", _repo_root / "schemas")).expanduser()
EXAMPLES_DIR = Path(os.getenv("XTR_EXAMPLES_DIR", _repo_root / "examples")).expanduser()


class EventExtraction(dspy.Signature):
    """You convert unstructured inputs into structured JSON. Only include fields that are present in the input. Omit fields that have no value."""

    schema: str = dspy.InputField(  # type: ignore
        desc="JSON schema describing the expected output object"
    )
    input_text: str = dspy.InputField(desc="Primary text content to extract data from")
    additional_context: str = dspy.InputField(
        desc="Additional context, metadata, or task-specific guidance"
    )
    output_json: str = dspy.OutputField(
        desc="A JSON object that strictly adheres to the provided schema"
    )


class ExtractionProgram(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(EventExtraction)

    def forward(self, schema, input_text, additional_context=""):
        result = self.predictor(
            schema=schema, input_text=input_text, additional_context=additional_context
        )
        return dspy.Prediction(output_json=result.output_json)


def load_schema(schema_name):
    """Load JSON schema from file."""
    schema_path = SCHEMAS_DIR / f"{schema_name}.json"
    
    if not schema_path.exists():
        console.print(f"[red]Error: Schema not found at {schema_path}[/red]")
        console.print("\nAvailable schemas:")
        for schema_file in sorted(SCHEMAS_DIR.glob("*.json")):
            console.print(f"  - {schema_file.stem}")
        sys.exit(1)
    
    schema = json.loads(schema_path.read_text())
    return json.dumps(schema), schema


def load_program(program_path):
    """Load compiled GEPA program from JSON or directory."""
    program_path = Path(program_path)
    
    if not program_path.exists():
        console.print(f"[red]Error: Program not found at {program_path}[/red]")
        sys.exit(1)
    
    try:
        # Try to load from directory first (full program with architecture)
        if program_path.is_dir():
            # For directory, use dspy.load to get the full program
            program = dspy.load(str(program_path))
            console.print(f"[green]Loaded full program from: {program_path}/[/green]")
        else:
            # For JSON or pickle files, create base program and load state
            program = ExtractionProgram()
            program.load(str(program_path))
            console.print(f"[green]Loaded program state from: {program_path}[/green]")
            
        return program
        
    except Exception as e:
        console.print(f"[red]Error loading program: {e}[/red]")
        console.print(f"[yellow]Make sure the program file exists and is compatible[/yellow]")
        sys.exit(1)


def run_inference(program, schema_str, input_text, additional_context="", expected_json=None):
    """Run inference on a single input."""
    try:
        # Run prediction
        prediction = program(
            schema=schema_str,
            input_text=input_text,
            additional_context=additional_context
        )
        
        output_json = prediction.output_json
        
        # Try to parse and pretty-print the JSON
        try:
            parsed = json.loads(output_json)
            formatted = json.dumps(parsed, indent=2)
        except json.JSONDecodeError:
            formatted = output_json
        
        # Calculate score if expected output is provided
        score = None
        if expected_json:
            example = dspy.Example(
                schema=schema_str,
                input_text=input_text,
                additional_context=additional_context,
                expected_json=expected_json,
                output_json=output_json
            ).with_inputs("schema", "input_text", "additional_context")
            
            score = precision_recall_metric(example, prediction)
        
        return {
            "success": True,
            "output": formatted,
            "raw_output": output_json,
            "score": score
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def load_example_json(example_path):
    """Load example from JSON file."""
    example_path = Path(example_path)
    
    if not example_path.exists():
        console.print(f"[red]Error: Example file not found at {example_path}[/red]")
        sys.exit(1)
    
    data = json.loads(example_path.read_text())
    
    if "input_text" not in data:
        console.print(f"[red]Error: Example file missing 'input_text' field[/red]")
        sys.exit(1)
    
    # expected_json can be either a dict or a JSON string in the file
    expected_json = data.get("expected_json")
    if expected_json and isinstance(expected_json, dict):
        expected_json = json.dumps(expected_json)
    
    return {
        "input_text": data["input_text"],
        "expected_json": expected_json,
        "additional_context": data.get("additional_context", "Extract details from the input. Only extract fields you can confidently identify from the input.")
    }


def load_example_set(example_set_name):
    """Load all examples from an example set directory."""
    examples_path = EXAMPLES_DIR / example_set_name
    
    if not examples_path.exists():
        console.print(f"[red]Error: Example set not found at {examples_path}[/red]")
        console.print("\nAvailable example sets:")
        for example_dir in sorted(EXAMPLES_DIR.iterdir()):
            if example_dir.is_dir():
                count = len(list(example_dir.glob("*.json")))
                if count > 0:
                    console.print(f"  - {example_dir.name} ({count} examples)")
        sys.exit(1)
    
    examples = []
    for json_file in sorted(examples_path.glob("*.json")):
        data = json.loads(json_file.read_text())
        
        if "input_text" not in data:
            console.print(f"[yellow]Warning: Skipping {json_file.name} (missing input_text)[/yellow]")
            continue
        
        # expected_json can be either a dict or a JSON string in the file
        expected_json = data.get("expected_json")
        if expected_json and isinstance(expected_json, dict):
            expected_json = json.dumps(expected_json)
        
        examples.append({
            "name": json_file.stem,
            "input_text": data["input_text"],
            "expected_json": expected_json,
            "additional_context": data.get("additional_context", "Extract details from the input. Only extract fields you can confidently identify from the input.")
        })
    
    return examples


def display_result(input_text, result, show_input=True):
    """Display inference result in a nice format."""
    if show_input:
        console.print(Panel(input_text, title="Input Text", border_style="cyan"))
    
    if result["success"]:
        syntax = Syntax(result["output"], "json", theme="monokai", line_numbers=False)
        
        title = "Extracted JSON"
        if result["score"] is not None:
            score_color = "green" if result["score"] >= 0.8 else "yellow" if result["score"] >= 0.5 else "red"
            title = f"Extracted JSON [bold {score_color}](Score: {result['score']:.3f})[/bold {score_color}]"
        
        console.print(Panel(syntax, title=title, border_style="green"))
    else:
        console.print(Panel(
            f"[red]Error: {result['error']}[/red]",
            title="Extraction Failed",
            border_style="red"
        ))


def main():
    parser = argparse.ArgumentParser(
        description="Non-interactive inference CLI for testing compiled GEPA programs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test with direct text input
  %(prog)s --program results.json --schema event --text "Meeting tomorrow at 2pm"
  
  # Test with piped input (reads from stdin)
  echo "Meeting tomorrow" | %(prog)s --program results.json --schema event
  
  # Test with an example JSON file
  %(prog)s --program results.json --schema event --example examples/event/conference.json
  
  # Test all examples from a set
  %(prog)s --program results.json --schema event --example-set event
  
  # Batch test with JSONL file
  %(prog)s --program results.json --schema event --batch inputs.jsonl
  
  # Batch test with piped JSONL
  cat inputs.jsonl | %(prog)s --program results.json --schema event --batch -
        """
    )
    
    parser.add_argument(
        "--program", "-p",
        required=True,
        type=str,
        help="Path to compiled program (.json, .pkl, or directory)"
    )
    
    parser.add_argument(
        "--schema", "-s",
        required=True,
        type=str,
        help="Schema name (e.g., 'event', 'contact_details')"
    )
    
    # Input options (mutually exclusive, but not required if reading from stdin)
    input_group = parser.add_mutually_exclusive_group(required=False)
    input_group.add_argument(
        "--text", "-t",
        type=str,
        help="Direct text input to extract from (or omit to read from stdin)"
    )
    input_group.add_argument(
        "--example", "-e",
        type=str,
        help="Path to example JSON file"
    )
    input_group.add_argument(
        "--example-set", "-E",
        type=str,
        help="Example set name to test all examples"
    )
    input_group.add_argument(
        "--batch", "-b",
        type=str,
        help="JSONL file with inputs (use '-' for stdin, one JSON object per line with 'input_text' field)"
    )
    
    parser.add_argument(
        "--context", "-c",
        type=str,
        default="Extract details from the input. Only extract fields you can confidently identify from the input.",
        help="Additional context for extraction"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed output including raw JSON"
    )
    
    args = parser.parse_args()
    
    # Check if we're reading from stdin
    import select
    stdin_has_data = select.select([sys.stdin], [], [], 0.0)[0]
    
    # Validate input arguments
    if not any([args.text, args.example, args.example_set, args.batch, stdin_has_data]):
        parser.error("One of --text, --example, --example-set, --batch, or stdin input is required")
    
    # Load schema
    console.print("\n[bold]Loading schema...[/bold]")
    schema_str, schema_obj = load_schema(args.schema)
    console.print(f"   Schema: [cyan]{args.schema}[/cyan]")
    
    # Configure DSPy LM (student model for inference)
    import os
    student_api_key = os.getenv("STUDENT_API_KEY", "not_needed")
    student_model = os.getenv("STUDENT_MODEL", "http://localhost:1234/v1")
    student_base_url = os.getenv("STUDENT_BASE_URL", "qwen3-coder-30b")
    student_max_tokens = int(os.getenv("STUDENT_MAX_TOKENS", "4000"))
    student_temperature = float(os.getenv("STUDENT_TEMPERATURE", "0.0"))
    
    student = dspy.LM(
        model=f"openai/{student_base_url}",
        api_base=student_model,
        api_key=student_api_key,
        max_tokens=student_max_tokens,
        temperature=student_temperature,
    )
    
    dspy.settings.configure(lm=student)
    console.print(f"   Model: {student_base_url} @ {student_model}")
    
    # Load program
    console.print("\n[bold]Loading compiled program...[/bold]")
    program = load_program(args.program)
    
    # Run inference based on input type
    console.print("\n[bold]Running inference...[/bold]\n")
    
    # Handle stdin input (when no explicit input argument is provided)
    if not any([args.text, args.example, args.example_set, args.batch]):
        # Read from stdin
        input_text = sys.stdin.read().strip()
        if not input_text:
            console.print("[red]Error: No input received from stdin[/red]")
            sys.exit(1)
        
        result = run_inference(
            program,
            schema_str,
            input_text,
            args.context
        )
        display_result(input_text, result)
        
    elif args.text:
        # Single text input
        result = run_inference(
            program,
            schema_str,
            args.text,
            args.context
        )
        display_result(args.text, result)
        
    elif args.example:
        # Single example file
        example = load_example_json(args.example)
        result = run_inference(
            program,
            schema_str,
            example["input_text"],
            example["additional_context"],
            example["expected_json"]
        )
        console.print(f"[bold]Example: {Path(args.example).stem}[/bold]\n")
        display_result(example["input_text"], result)
        
        if example["expected_json"] and args.verbose:
            console.print("\n[bold]Expected Output:[/bold]")
            try:
                parsed = json.loads(example["expected_json"])
                syntax = Syntax(json.dumps(parsed, indent=2), "json", theme="monokai", line_numbers=False)
                console.print(Panel(syntax, border_style="yellow"))
            except json.JSONDecodeError:
                console.print(Panel(example["expected_json"], border_style="yellow"))
        
    elif args.example_set:
        # All examples from a set
        examples = load_example_set(args.example_set)
        console.print(f"[bold]Testing {len(examples)} examples from '{args.example_set}'[/bold]\n")
        
        results = []
        for i, example in enumerate(examples, 1):
            console.print(f"\n[bold cyan]Example {i}/{len(examples)}: {example['name']}[/bold cyan]")
            
            result = run_inference(
                program,
                schema_str,
                example["input_text"],
                example["additional_context"],
                example["expected_json"]
            )
            
            display_result(example["input_text"], result, show_input=not args.verbose)
            
            results.append({
                "name": example["name"],
                "success": result["success"],
                "score": result["score"]
            })
        
        # Summary table
        console.print("\n" + "=" * 60)
        console.print("[bold]SUMMARY[/bold]")
        console.print("=" * 60)
        
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Example", style="cyan")
        table.add_column("Status", justify="center")
        table.add_column("Score", justify="right")
        
        total_score = 0
        success_count = 0
        
        for r in results:
            status = "[green]✓[/green]" if r["success"] else "[red]✗[/red]"
            score_str = f"{r['score']:.3f}" if r["score"] is not None else "N/A"
            
            if r["success"] and r["score"] is not None:
                total_score += r["score"]
                success_count += 1
                
                if r["score"] >= 0.8:
                    score_color = "green"
                elif r["score"] >= 0.5:
                    score_color = "yellow"
                else:
                    score_color = "red"
                score_str = f"[{score_color}]{score_str}[/{score_color}]"
            
            table.add_row(r["name"], status, score_str)
        
        console.print(table)
        
        if success_count > 0:
            avg_score = total_score / success_count
            console.print(f"\nAverage score: [cyan]{avg_score:.3f}[/cyan] ({avg_score * 100:.1f}%)")
            console.print(f"Success rate: [cyan]{success_count}/{len(results)}[/cyan] ({success_count / len(results) * 100:.1f}%)")
        
    elif args.batch:
        # Batch JSONL input
        if args.batch == "-":
            # Read from stdin
            lines = sys.stdin.read().strip().split("\n")
        else:
            batch_path = Path(args.batch)
            
            if not batch_path.exists():
                console.print(f"[red]Error: Batch file not found at {batch_path}[/red]")
                sys.exit(1)
            
            lines = batch_path.read_text().strip().split("\n")
        console.print(f"[bold]Processing {len(lines)} inputs from batch file[/bold]\n")
        
        results = []
        for i, line in enumerate(lines, 1):
            try:
                data = json.loads(line)
                input_text = data.get("input_text")
                expected_json = data.get("expected_json")
                additional_context = data.get("additional_context", args.context)
                
                if not input_text:
                    console.print(f"[yellow]Warning: Line {i} missing 'input_text', skipping[/yellow]")
                    continue
                
                console.print(f"\n[bold cyan]Input {i}/{len(lines)}[/bold cyan]")
                
                result = run_inference(
                    program,
                    schema_str,
                    input_text,
                    additional_context,
                    expected_json
                )
                
                display_result(input_text, result, show_input=not args.verbose)
                
                results.append({
                    "line": i,
                    "success": result["success"],
                    "score": result["score"]
                })
                
            except json.JSONDecodeError as e:
                console.print(f"[red]Error parsing line {i}: {e}[/red]")
        
        # Summary
        console.print("\n" + "=" * 60)
        console.print("[bold]SUMMARY[/bold]")
        console.print("=" * 60)
        
        success_count = sum(1 for r in results if r["success"])
        total_score = sum(r["score"] for r in results if r["success"] and r["score"] is not None)
        scored_count = sum(1 for r in results if r["success"] and r["score"] is not None)
        
        console.print(f"Total inputs: {len(results)}")
        console.print(f"Successful: {success_count}/{len(results)} ({success_count / len(results) * 100:.1f}%)")
        
        if scored_count > 0:
            avg_score = total_score / scored_count
            console.print(f"Average score: [cyan]{avg_score:.3f}[/cyan] ({avg_score * 100:.1f}%)")


if __name__ == "__main__":
    main()
