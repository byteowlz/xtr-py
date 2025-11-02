#!/usr/bin/env python3
"""
GEPA CLI v3 - With comprehensive logging and MLflow tracking.
Saves all metrics, prompts, and results to dated subdirectories.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import dspy
from dspy.evaluate import Evaluate
from dspy.teleprompt import GEPA
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from dotenv import load_dotenv

from metrics import precision_recall_metric

console = Console()

# Load environment variables
load_dotenv()

# Base paths - configurable via environment variables
# Default to repo directories if not set
_repo_root = Path(__file__).parent
SCHEMAS_DIR = Path(os.getenv("XTR_SCHEMAS_DIR", _repo_root / "schemas")).expanduser()
EXAMPLES_DIR = Path(os.getenv("XTR_EXAMPLES_DIR", _repo_root / "examples")).expanduser()
RESULTS_DIR = Path(os.getenv("XTR_OUTPUT_DIR", _repo_root / "results")).expanduser()


class EventExtraction(dspy.Signature):
    """You convert unstructured inputs into structured JSON. Only include fields that are present in the input. Omit fields that have no value."""

    schema: str = dspy.InputField(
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


def get_preset_config(preset_name):
    """Get GEPA configuration for a given preset."""
    presets = {
        "fast": {
            "auto_mode": "light",
            "reflection_minibatch_size": 2,
            "eval_minibatch_size": 3,
            "num_threads": 1,
            "description": "Fast exploration, lower accuracy",
        },
        "balanced": {
            "auto_mode": "light",
            "reflection_minibatch_size": 3,
            "eval_minibatch_size": 4,
            "num_threads": 1,
            "description": "Recommended: Good balance of speed and quality",
        },
        "thorough": {
            "auto_mode": "medium",
            "reflection_minibatch_size": 5,
            "eval_minibatch_size": 6,
            "num_threads": 1,
            "description": "Thorough optimization, slower but more accurate",
        },
    }
    return presets.get(preset_name, presets["balanced"])


def display_presets():
    """Display available presets with descriptions."""
    table = Table(
        title="GEPA Configuration Presets",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("No.", style="cyan", justify="right", width=4)
    table.add_column("Name", style="green", width=12)
    table.add_column("Auto Mode", style="yellow", width=10)
    table.add_column("Reflection", justify="right", style="cyan", width=12)
    table.add_column("Eval Batch", justify="right", style="cyan", width=12)
    table.add_column("Description", style="dim", width=40)

    presets = ["fast", "balanced", "thorough"]
    for idx, preset_name in enumerate(presets, 1):
        config = get_preset_config(preset_name)
        table.add_row(
            str(idx),
            preset_name,
            config["auto_mode"],
            str(config["reflection_minibatch_size"]),
            str(config["eval_minibatch_size"]),
            config["description"],
        )

    console.print(table)


def get_available_example_sets():
    """List all available example sets in the examples directory."""
    if not EXAMPLES_DIR.exists():
        return []

    example_sets = []
    for item in EXAMPLES_DIR.iterdir():
        if item.is_dir():
            json_files = list(item.glob("*.json"))
            if json_files:
                example_sets.append(
                    {"name": item.name, "path": item, "count": len(json_files)}
                )

    return sorted(example_sets, key=lambda x: x["name"])


def display_example_sets(example_sets):
    """Display available example sets in a nice table."""
    table = Table(
        title="Available Example Sets", show_header=True, header_style="bold magenta"
    )
    table.add_column("No.", style="cyan", justify="right", width=4)
    table.add_column("Name", style="green", width=20)
    table.add_column("Examples", justify="right", style="yellow", width=10)
    table.add_column("Schema", justify="center", style="dim", width=8)

    for idx, ex_set in enumerate(example_sets, 1):
        schema_exists = (SCHEMAS_DIR / f"{ex_set['name']}.json").exists()
        schema_status = "[green]✓[/green]" if schema_exists else "[red]✗[/red]"
        table.add_row(str(idx), ex_set["name"], str(ex_set["count"]), schema_status)

    console.print(table)


def load_examples(example_set_name):
    """Load training examples from JSON files for a given example set."""
    schema_path = SCHEMAS_DIR / f"{example_set_name}.json"
    examples_path = EXAMPLES_DIR / example_set_name

    if not schema_path.exists():
        console.print(f"[red]Error: Schema not found at {schema_path}[/red]")
        sys.exit(1)

    if not examples_path.exists():
        console.print(
            f"[red]Error: Examples directory not found at {examples_path}[/red]"
        )
        sys.exit(1)

    schema = json.loads(schema_path.read_text())
    schema_str = json.dumps(schema)

    examples = []
    for json_file in sorted(examples_path.glob("*.json")):
        data = json.loads(json_file.read_text())

        if "expected_json" not in data:
            console.print(
                f"[yellow]Warning: Skipping {json_file.name} (missing expected_json)[/yellow]"
            )
            continue

        # expected_json can be either a dict or a JSON string in the file
        expected_json = data["expected_json"]
        if isinstance(expected_json, dict):
            expected_json = json.dumps(expected_json)

        example = dspy.Example(
            schema=schema_str,
            input_text=data["input_text"],
            additional_context="Extract details from the input. Only extract fields you can confidently identify from the input.",
            expected_json=expected_json,
        ).with_inputs("schema", "input_text", "additional_context")

        examples.append(example)

    return examples, schema_str


def save_results(
    run_dir,
    config,
    baseline_score,
    optimized_score,
    improvement,
    optimized_program,
    examples,
):
    """Save all results to the run directory."""

    # Save configuration
    config_file = run_dir / "config.json"
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)
    console.print(f"[dim]Saved config to: {config_file}[/dim]")

    # Save metrics
    metrics = {
        "baseline_score": float(baseline_score),
        "optimized_score": float(optimized_score),
        "improvement": float(improvement),
        "improvement_percentage": float(improvement * 100),
        "num_examples": len(examples),
        "timestamp": datetime.now().isoformat(),
    }

    metrics_file = run_dir / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    console.print(f"[dim]Saved metrics to: {metrics_file}[/dim]")

    # Try to extract and save the optimized instruction
    instruction = None
    try:
        if hasattr(optimized_program, "predictor"):
            pred = optimized_program.predictor

            # Try extended_signature first
            if hasattr(pred, "extended_signature") and pred.extended_signature:
                sig = pred.extended_signature
                if hasattr(sig, "instructions") and sig.instructions:
                    instruction = sig.instructions
                elif hasattr(sig, "__doc__") and sig.__doc__:
                    instruction = sig.__doc__

            # Fall back to regular signature
            if not instruction and hasattr(pred, "signature") and pred.signature:
                sig = pred.signature
                if hasattr(sig, "instructions") and sig.instructions:
                    instruction = sig.instructions
                elif hasattr(sig, "__doc__") and sig.__doc__:
                    instruction = sig.__doc__

            # Try to access the predict module's signature
            if not instruction and hasattr(pred, "predict"):
                predict_module = pred.predict
                if hasattr(predict_module, "signature") and predict_module.signature:
                    sig = predict_module.signature
                    if hasattr(sig, "instructions") and sig.instructions:
                        instruction = sig.instructions
    except Exception as e:
        console.print(f"[dim]Could not extract instruction: {e}[/dim]")

    # If we didn't find the instruction yet, try to load it from the saved JSON
    if not instruction:
        try:
            # First save the program so we can read from it
            program_file_json_temp = run_dir / "optimized_program_temp.json"
            optimized_program.save(str(program_file_json_temp), save_program=False)

            # Read the saved JSON
            saved_state = json.loads(program_file_json_temp.read_text())

            # Navigate to the instruction
            if "predictor.predict" in saved_state:
                predict_state = saved_state["predictor.predict"]
                if (
                    "signature" in predict_state
                    and "instructions" in predict_state["signature"]
                ):
                    instruction = predict_state["signature"]["instructions"]

            # Clean up temp file
            program_file_json_temp.unlink()
        except Exception as e:
            console.print(
                f"[dim]Could not extract instruction from saved state: {e}[/dim]"
            )

    if instruction:
        instruction_file = run_dir / "optimized_instruction.txt"
        with open(instruction_file, "w") as f:
            f.write(instruction)
        console.print(f"[dim]Saved instruction to: {instruction_file}[/dim]")
    else:
        # Save a note about the instruction
        instruction_file = run_dir / "optimized_instruction.txt"
        with open(instruction_file, "w") as f:
            f.write(f"Optimized instruction not extractable.\n")
            f.write(f"However, improvement was achieved: +{improvement:.3f}\n")
            f.write(
                f"The optimized program state is saved in optimized_program.json or optimized_program.pkl\n"
            )
        console.print(f"[dim]Saved note to: {instruction_file}[/dim]")

    # Save the optimized program state using DSPy's recommended JSON format
    # According to DSPy docs: "We recommend saving the state to a JSON file because it is safer and readable"
    program_file_json = run_dir / "optimized_program.json"
    program_file_pkl = run_dir / "optimized_program.pkl"

    try:
        # Try JSON first (DSPy recommended format)
        optimized_program.save(str(program_file_json), save_program=False)
        console.print(f"[dim]Saved program state to: {program_file_json}[/dim]")
    except Exception as e:
        console.print(
            f"[yellow]Warning: Could not save program state to JSON: {e}[/yellow]"
        )
        console.print(f"[dim]Attempting pickle format as fallback...[/dim]")
        # Try pickle as fallback (for non-serializable objects like dspy.Image or datetime)
        try:
            optimized_program.save(str(program_file_pkl), save_program=False)
            console.print(
                f"[dim]Saved program state to: {program_file_pkl} (pickle format)[/dim]"
            )
        except Exception as e2:
            console.print(f"[red]Error: Could not save program state: {e2}[/red]")
            # Create error file
            with open(run_dir / "save_error.txt", "w") as f:
                f.write(f"Failed to save optimized program state:\n")
                f.write(f"JSON save error: {e}\n")
                f.write(f"Pickle save error: {e2}\n")
                f.write(f"\nYou can still use the optimized program in this session.\n")

    # Optionally, also save the whole program (architecture + state) for easier loading
    program_dir = run_dir / "optimized_program"
    try:
        optimized_program.save(str(program_dir), save_program=True)
        console.print(
            f"[dim]Saved full program (architecture + state) to: {program_dir}/[/dim]"
        )
    except Exception as e:
        console.print(f"[yellow]Warning: Could not save full program: {e}[/yellow]")

    # Save the final optimized prompt/instruction to a separate file
    final_prompt_file = run_dir / "final_prompt.txt"
    try:
        # Try to get the actual prompt used by the optimized program
        if hasattr(optimized_program, "predictor"):
            pred = optimized_program.predictor
            prompt_info = []

            # Try extended_signature first
            if hasattr(pred, "extended_signature") and pred.extended_signature:
                sig = pred.extended_signature
                prompt_info.append("=== Extended Signature ===")
                if hasattr(sig, "instructions") and sig.instructions:
                    prompt_info.append(sig.instructions)
                else:
                    prompt_info.append(str(sig))

            # Try regular signature
            elif hasattr(pred, "signature") and pred.signature:
                sig = pred.signature
                prompt_info.append("=== Signature ===")
                if hasattr(sig, "instructions") and sig.instructions:
                    prompt_info.append(sig.instructions)
                else:
                    prompt_info.append(str(sig))

            # Try to access the predict module's signature
            if not prompt_info and hasattr(pred, "predict"):
                predict_module = pred.predict
                if hasattr(predict_module, "signature") and predict_module.signature:
                    sig = predict_module.signature
                    prompt_info.append("=== Predict Module Signature ===")
                    if hasattr(sig, "instructions") and sig.instructions:
                        prompt_info.append(sig.instructions)
                    else:
                        prompt_info.append(str(sig))

            # Get demos if available
            if hasattr(pred, "demos") and pred.demos:
                prompt_info.append("\n=== Demos ===")
                for i, demo in enumerate(pred.demos[:3]):  # Limit to first 3 demos
                    prompt_info.append(f"\nDemo {i + 1}:")
                    prompt_info.append(str(demo))

            # If no prompt info found yet, try loading from the JSON file
            if not prompt_info:
                try:
                    # The program should already be saved at this point
                    if program_file_json.exists():
                        saved_state = json.loads(program_file_json.read_text())
                        if "predictor.predict" in saved_state:
                            predict_state = saved_state["predictor.predict"]
                            if "signature" in predict_state:
                                sig_data = predict_state["signature"]
                                prompt_info.append(
                                    "=== Optimized Signature (from saved state) ==="
                                )
                                if (
                                    "instructions" in sig_data
                                    and sig_data["instructions"]
                                ):
                                    prompt_info.append(sig_data["instructions"])
                                else:
                                    prompt_info.append(json.dumps(sig_data, indent=2))
                except Exception as e:
                    console.print(f"[dim]Could not read from saved JSON: {e}[/dim]")

            if prompt_info:
                with open(final_prompt_file, "w") as f:
                    f.write("\n".join(prompt_info))
                console.print(f"[dim]Saved final prompt to: {final_prompt_file}[/dim]")
            else:
                with open(final_prompt_file, "w") as f:
                    f.write(
                        "No prompt information could be extracted from the optimized program.\n"
                    )
        else:
            with open(final_prompt_file, "w") as f:
                f.write("No predictor found in optimized program.\n")
    except Exception as e:
        console.print(f"[yellow]Warning: Could not extract final prompt: {e}[/yellow]")
        with open(final_prompt_file, "w") as f:
            f.write(f"Error extracting final prompt: {e}\n")

    # Save a summary
    summary_file = run_dir / "summary.txt"
    with open(summary_file, "w") as f:
        f.write(f"GEPA Optimization Summary\n")
        f.write(f"=" * 60 + "\n\n")
        f.write(f"Example Set: {config['example_set']}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Examples used: {config['num_examples']}\n")
        f.write(f"  Auto mode: {config['auto_mode']}\n")
        f.write(f"  Reflection minibatch: {config['reflection_minibatch_size']}\n")
        f.write(f"  Eval minibatch: {config['eval_minibatch_size']}\n")
        f.write(f"  Threads: {config['num_threads']}\n\n")
        f.write(f"Results:\n")
        f.write(
            f"  Baseline score:  {baseline_score:.3f} ({baseline_score * 100:.1f}%)\n"
        )
        f.write(
            f"  Optimized score: {optimized_score:.3f} ({optimized_score * 100:.1f}%)\n"
        )
        f.write(
            f"  Improvement:     {improvement:+.3f} ({improvement * 100:+.1f}%)\n\n"
        )

        if instruction:
            f.write(f"Optimized Instruction:\n")
            f.write(f"-" * 60 + "\n")
            f.write(f"{instruction}\n")
            f.write(f"-" * 60 + "\n")
        else:
            f.write(f"Optimized instruction could not be extracted.\n")
            f.write(
                f"See optimized_program.json or optimized_program/ directory for the full program.\n"
            )

    console.print(f"[dim]Saved summary to: {summary_file}[/dim]")

    return metrics, instruction


def log_to_mlflow(config, metrics, instruction, run_dir):
    """Log results to MLflow if configured."""
    mlflow_url = os.getenv("MLFLOW_URL")

    if not mlflow_url:
        console.print("[dim]MLflow URL not set in .env, skipping MLflow logging[/dim]")
        return

    try:
        import mlflow

        mlflow.set_tracking_uri(mlflow_url)

        experiment_name = f"gepa_{config['example_set']}"
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(
            run_name=f"{config['example_set']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ):
            # Log parameters
            mlflow.log_param("example_set", config["example_set"])
            mlflow.log_param("num_examples", config["num_examples"])
            mlflow.log_param("auto_mode", config["auto_mode"])
            mlflow.log_param(
                "reflection_minibatch_size", config["reflection_minibatch_size"]
            )
            mlflow.log_param("eval_minibatch_size", config["eval_minibatch_size"])
            mlflow.log_param("num_threads", config["num_threads"])

            # Log metrics
            mlflow.log_metric("baseline_score", metrics["baseline_score"])
            mlflow.log_metric("optimized_score", metrics["optimized_score"])
            mlflow.log_metric("improvement", metrics["improvement"])
            mlflow.log_metric(
                "improvement_percentage", metrics["improvement_percentage"]
            )

            # Log artifacts
            mlflow.log_artifacts(str(run_dir))

            # Log instruction as text artifact if available
            if instruction:
                mlflow.log_text(instruction, "optimized_instruction.txt")

            console.print(f"[green]✓ Logged to MLflow at {mlflow_url}[/green]")
            console.print(f"[green]  Experiment: {experiment_name}[/green]")

    except Exception as e:
        console.print(f"[yellow]Warning: Could not log to MLflow: {e}[/yellow]")


def run_gepa(
    example_set_name,
    num_examples=None,
    auto_mode="light",
    reflection_minibatch_size=3,
    eval_minibatch_size=4,
    num_threads=1,
):
    """Run GEPA optimization on the selected example set."""

    # Create run directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (
        RESULTS_DIR
        / datetime.now().strftime("%Y-%m-%d")
        / f"{example_set_name}_{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        Panel(
            f"Running GEPA on: [bold cyan]{example_set_name}[/bold cyan]\n"
            f"[yellow]Using precision-focused metric[/yellow]\n"
            f"[dim]Results will be saved to: {run_dir}[/dim]"
        )
    )

    # Store configuration
    config = {
        "example_set": example_set_name,
        "num_examples": num_examples,
        "auto_mode": auto_mode,
        "reflection_minibatch_size": reflection_minibatch_size,
        "eval_minibatch_size": eval_minibatch_size,
        "num_threads": num_threads,
        "timestamp": timestamp,
        "run_dir": str(run_dir),
    }

    console.print("\n[bold]Configuring models...[/bold]")

    # Load model configurations from environment variables
    teacher_api_key = os.getenv("TEACHER_API_KEY", "not_needed")
    teacher_model = os.getenv("TEACHER_MODEL", "genaihulk:8080/v1")
    teacher_base_url = os.getenv("TEACHER_BASE_URL", "gpt-oss-120B")
    teacher_max_tokens = int(os.getenv("TEACHER_MAX_TOKENS", "4000"))  # DSPy default
    teacher_temperature = float(os.getenv("TEACHER_TEMPERATURE", "0.0"))  # DSPy default

    student_api_key = os.getenv("STUDENT_API_KEY", "not_needed")
    student_model = os.getenv("STUDENT_MODEL", "http://localhost:1234/v1")
    student_base_url = os.getenv("STUDENT_BASE_URL", "qwen3-coder-30b")
    student_max_tokens = int(os.getenv("STUDENT_MAX_TOKENS", "4000"))  # DSPy default
    student_temperature = float(os.getenv("STUDENT_TEMPERATURE", "0.0"))  # DSPy default

    teacher = dspy.LM(
        model=f"openai/{teacher_base_url}",
        api_base=f"http://{teacher_model}",
        api_key=teacher_api_key,
        max_tokens=teacher_max_tokens,
        temperature=teacher_temperature,
    )

    student = dspy.LM(
        model=f"openai/{student_base_url}",
        api_base=student_model,
        api_key=student_api_key,
        max_tokens=student_max_tokens,
        temperature=student_temperature,
    )

    console.print("[bold]Loading examples...[/bold]")
    all_examples, schema_str = load_examples(example_set_name)
    console.print(f"   Loaded [cyan]{len(all_examples)}[/cyan] total examples")

    if num_examples and num_examples < len(all_examples):
        examples = all_examples[:num_examples]
        console.print(
            f"   Using [yellow]{num_examples}[/yellow] examples for optimization"
        )
        console.print(
            f"   [dim](Using fewer examples allows GEPA to explore more diverse solutions)[/dim]"
        )
    else:
        examples = all_examples
        num_examples = len(examples)
        console.print(f"   Using [yellow]all {len(examples)}[/yellow] examples")

    # Update config with actual num_examples
    config["num_examples"] = num_examples

    dspy.settings.configure(lm=student)
    program = ExtractionProgram()

    minibatch_size = min(eval_minibatch_size, len(examples))
    console.print(
        f"\n[bold]Baseline evaluation (first {minibatch_size} examples)...[/bold]"
    )
    eval_baseline = Evaluate(
        devset=examples[:minibatch_size],
        metric=precision_recall_metric,
        num_threads=num_threads,
    )
    baseline_result = eval_baseline(program)
    baseline_score = baseline_result.score
    console.print(f"   Baseline score: [yellow]{baseline_score:.3f}[/yellow]")

    console.print("\n[bold]Running GEPA optimization...[/bold]")
    console.print(f"   Auto mode: [cyan]{auto_mode}[/cyan]")
    console.print(
        f"   Reflection minibatch size: [cyan]{reflection_minibatch_size}[/cyan]"
    )
    console.print(f"   Evaluation minibatch size: [cyan]{eval_minibatch_size}[/cyan]")
    console.print(f"   Threads: [cyan]{num_threads}[/cyan]")
    console.print(
        f"   Metric: [yellow]Precision-focused (correct fields / predicted fields)[/yellow]"
    )
    console.print(
        f"   Reflection LM: {teacher_base_url} @ {teacher_model} (max_tokens={teacher_max_tokens}, temperature={teacher_temperature})"
    )
    console.print(
        f"   Student model: {student_base_url} @ {student_model} (max_tokens={student_max_tokens}, temperature={student_temperature})"
    )

    optimizer = GEPA(
        metric=precision_recall_metric,
        auto=auto_mode,
        reflection_minibatch_size=reflection_minibatch_size,
        reflection_lm=teacher,
        track_stats=True,
        num_threads=num_threads,
    )

    console.print("\n" + "=" * 60)
    optimized_program = optimizer.compile(student=program, trainset=examples)
    console.print("=" * 60)

    console.print(
        f"\n[bold]Optimized evaluation (first {minibatch_size} examples)...[/bold]"
    )
    eval_optimized = Evaluate(
        devset=examples[:minibatch_size],
        metric=precision_recall_metric,
        num_threads=num_threads,
    )
    optimized_result = eval_optimized(optimized_program)
    optimized_score = optimized_result.score

    improvement = optimized_score - baseline_score
    improvement_color = (
        "green" if improvement > 0 else "red" if improvement < 0 else "yellow"
    )

    console.print("\n" + "=" * 60)
    console.print("[bold]RESULTS[/bold]")
    console.print("=" * 60)
    console.print(
        f"Baseline score:  [yellow]{baseline_score:.3f}[/yellow] ({baseline_score * 100:.1f}%)"
    )
    console.print(
        f"Optimized score: [cyan]{optimized_score:.3f}[/cyan] ({optimized_score * 100:.1f}%)"
    )
    console.print(
        f"Improvement:     [{improvement_color}]{improvement:+.3f}[/{improvement_color}] ({improvement * 100:+.1f}%)"
    )
    console.print("=" * 60)

    # Save all results
    console.print(f"\n[bold]Saving results to: {run_dir}[/bold]")
    metrics, instruction = save_results(
        run_dir,
        config,
        baseline_score,
        optimized_score,
        improvement,
        optimized_program,
        examples,
    )

    # Log to MLflow if configured
    log_to_mlflow(config, metrics, instruction, run_dir)

    # Print optimized instruction if available
    console.print("\n" + "=" * 60)
    console.print("[bold]OPTIMIZED INSTRUCTION[/bold]")
    console.print("=" * 60)

    if instruction and len(str(instruction)) > 10:
        console.print(instruction)
    else:
        console.print(
            "[dim]Instruction not extractable, but optimization succeeded![/dim]"
        )
        console.print(
            f"[dim]Check {run_dir / 'optimized_program.json'} or {run_dir / 'optimized_program/'} for the full program[/dim]"
        )

    console.print("=" * 60)

    if improvement > 0:
        console.print(
            f"\n[green]✓ GEPA found improvements! (+{improvement * 100:.1f}%)[/green]"
        )
    else:
        console.print(f"\n[yellow]GEPA did not improve on baseline[/yellow]")

    console.print(f"\n[bold cyan]All results saved to:[/bold cyan]")
    console.print(f"  [cyan]{run_dir}[/cyan]")
    console.print(f"\n[dim]Files created:[/dim]")
    console.print(f"  [dim]- config.json                (run configuration)[/dim]")
    console.print(f"  [dim]- metrics.json               (all scores)[/dim]")
    console.print(f"  [dim]- summary.txt                (human-readable summary)[/dim]")
    console.print(f"  [dim]- optimized_instruction.txt  (extracted instruction)[/dim]")
    console.print(
        f"  [dim]- final_prompt.txt           (complete prompt with demos)[/dim]"
    )
    console.print(
        f"  [dim]- optimized_program.json     (program state - JSON format)[/dim]"
    )
    console.print(f"  [dim]- optimized_program/         (full program directory)[/dim]")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="DSPy GEPA CLI - Precision-focused extraction with full logging"
    )
    parser.add_argument(
        "--example-set", "-e", type=str, help="Example set name (non-interactive mode)"
    )
    parser.add_argument(
        "--num-examples",
        "-n",
        type=int,
        help="Number of examples to use for optimization",
    )
    parser.add_argument(
        "--auto-mode",
        "-a",
        type=str,
        choices=["light", "medium", "heavy"],
        help="GEPA auto mode: light (fast), medium (balanced), heavy (thorough)",
    )
    parser.add_argument(
        "--reflection-batch",
        "-r",
        type=int,
        help="Reflection minibatch size (examples used for prompt reflection, default: 3)",
    )
    parser.add_argument(
        "--eval-batch",
        "-b",
        type=int,
        help="Evaluation minibatch size (examples used for baseline/final eval, default: 4)",
    )
    parser.add_argument(
        "--threads", "-t", type=int, help="Number of parallel threads (default: 1)"
    )
    parser.add_argument(
        "--preset",
        "-p",
        type=str,
        choices=["fast", "balanced", "thorough"],
        help="Use a preset configuration (overrides other settings)",
    )
    args = parser.parse_args()

    if args.preset:
        config = get_preset_config(args.preset)
        auto_mode = config["auto_mode"]
        reflection_minibatch_size = config["reflection_minibatch_size"]
        eval_minibatch_size = config["eval_minibatch_size"]
        num_threads = config["num_threads"]
    else:
        auto_mode = args.auto_mode if args.auto_mode else "light"
        reflection_minibatch_size = (
            args.reflection_batch if args.reflection_batch else 3
        )
        eval_minibatch_size = args.eval_batch if args.eval_batch else 4
        num_threads = args.threads if args.threads else 1

    example_sets = get_available_example_sets()

    if not example_sets:
        console.print(f"[red]No example sets found in {EXAMPLES_DIR}[/red]")
        console.print(
            "[yellow]Tip: Set XTR_EXAMPLES_DIR in .env to use a custom location[/yellow]"
        )
        sys.exit(1)

    if args.example_set:
        selected_set = None
        for ex_set in example_sets:
            if ex_set["name"] == args.example_set:
                selected_set = ex_set
                break

        if not selected_set:
            console.print(
                f"[red]Error: Example set '{args.example_set}' not found[/red]"
            )
            console.print("\nAvailable example sets:")
            for ex_set in example_sets:
                console.print(f"  - {ex_set['name']}")
            sys.exit(1)

        num_examples = args.num_examples if args.num_examples else selected_set["count"]
        if num_examples > selected_set["count"]:
            console.print(
                f"[yellow]Warning: Requested {num_examples} examples but only {selected_set['count']} available[/yellow]"
            )
            num_examples = selected_set["count"]

        run_gepa(
            selected_set["name"],
            num_examples,
            auto_mode,
            reflection_minibatch_size,
            eval_minibatch_size,
            num_threads,
        )
        return

    console.print(
        Panel.fit(
            "[bold cyan]DSPy GEPA CLI[/bold cyan]\n"
            "Precision-focused extraction with full logging\n"
            "[dim]Results saved to dated subdirectories + optional MLflow[/dim]",
            border_style="cyan",
        )
    )

    console.print()
    display_example_sets(example_sets)
    console.print()

    while True:
        choice = Prompt.ask(
            "Select an example set",
            choices=[str(i) for i in range(1, len(example_sets) + 1)] + ["q"],
            default="1",
        )

        if choice.lower() == "q":
            console.print("[yellow]Exiting...[/yellow]")
            sys.exit(0)

        try:
            idx = int(choice) - 1
            selected_set = example_sets[idx]
            break
        except (ValueError, IndexError):
            console.print("[red]Invalid selection. Please try again.[/red]")

    console.print()
    total_examples = selected_set["count"]
    console.print(
        f"[cyan]{selected_set['name']}[/cyan] has [yellow]{total_examples}[/yellow] examples"
    )
    console.print(
        "[dim]Using fewer examples allows GEPA to explore more diverse solutions within the same budget[/dim]"
    )
    console.print()

    if args.num_examples:
        num_examples = args.num_examples
        if num_examples > total_examples:
            console.print(
                f"[yellow]Warning: Requested {num_examples} examples but only {total_examples} available[/yellow]"
            )
            num_examples = total_examples
    else:
        num_examples_str = Prompt.ask(
            f"How many examples to use for optimization? (1-{total_examples})",
            default=str(total_examples),
        )

        try:
            num_examples = int(num_examples_str)
            if num_examples < 1 or num_examples > total_examples:
                console.print(
                    f"[yellow]Invalid number. Using all {total_examples} examples.[/yellow]"
                )
                num_examples = total_examples
        except ValueError:
            console.print(
                f"[yellow]Invalid input. Using all {total_examples} examples.[/yellow]"
            )
            num_examples = total_examples

    console.print()
    console.print("[bold]GEPA Configuration[/bold]")
    console.print()
    display_presets()
    console.print()

    config_choice = Prompt.ask(
        "Select configuration preset", choices=["1", "2", "3", "custom"], default="2"
    )

    if config_choice == "custom":
        console.print("\n[bold]Custom Configuration[/bold]")
        console.print("[dim]Press Enter to use default values[/dim]\n")

        auto_mode = Prompt.ask(
            "Auto mode", choices=["light", "medium", "heavy"], default="light"
        )

        reflection_minibatch_size = int(
            Prompt.ask(
                "Reflection minibatch size (examples for prompt reflection)",
                default="3",
            )
        )

        eval_minibatch_size = int(
            Prompt.ask(
                "Evaluation minibatch size (examples for baseline/final eval)",
                default="4",
            )
        )

        num_threads = int(Prompt.ask("Number of threads", default="1"))
    else:
        preset_names = ["fast", "balanced", "thorough"]
        preset = preset_names[int(config_choice) - 1]
        config = get_preset_config(preset)
        auto_mode = config["auto_mode"]
        reflection_minibatch_size = config["reflection_minibatch_size"]
        eval_minibatch_size = config["eval_minibatch_size"]
        num_threads = config["num_threads"]
        console.print(
            f"\n[green]Using '{preset}' preset: {config['description']}[/green]"
        )

    console.print()
    run_gepa(
        selected_set["name"],
        num_examples,
        auto_mode,
        reflection_minibatch_size,
        eval_minibatch_size,
        num_threads,
    )


if __name__ == "__main__":
    main()
