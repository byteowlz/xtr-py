#!/usr/bin/env python3
"""
Utility script to extract optimized instructions from existing GEPA results.
This fixes results where the instruction wasn't properly extracted.
"""

import json
import os
import sys
from pathlib import Path
from rich.console import Console
from dotenv import load_dotenv

console = Console()
load_dotenv()

# Base paths - configurable via environment variables
# Default to repo directories if not set
_repo_root = Path(__file__).parent
RESULTS_DIR = Path(os.getenv("XTR_OUTPUT_DIR", _repo_root / "results")).expanduser()

def extract_instruction_from_json(json_file: Path) -> str | None:
    """Extract the optimized instruction from a saved program JSON file."""
    try:
        data = json.loads(json_file.read_text())
        
        if "predictor.predict" in data:
            predict_state = data["predictor.predict"]
            if "signature" in predict_state and "instructions" in predict_state["signature"]:
                return predict_state["signature"]["instructions"]
        
        return None
    except Exception as e:
        console.print(f"[red]Error reading {json_file}: {e}[/red]")
        return None


def process_result_dir(result_dir: Path) -> bool:
    """Process a single result directory and extract instructions."""
    json_file = result_dir / "optimized_program.json"
    instruction_file = result_dir / "optimized_instruction.txt"
    final_prompt_file = result_dir / "final_prompt.txt"
    
    if not json_file.exists():
        console.print(f"[yellow]Skipping {result_dir.name}: no optimized_program.json[/yellow]")
        return False
    
    instruction = extract_instruction_from_json(json_file)
    
    if not instruction:
        console.print(f"[yellow]No instruction found in {result_dir.name}[/yellow]")
        return False
    
    # Save the extracted instruction
    with open(instruction_file, "w") as f:
        f.write(instruction)
    
    # Save to final_prompt.txt as well
    with open(final_prompt_file, "w") as f:
        f.write("=== Optimized Instruction ===\n")
        f.write(instruction)
    
    console.print(f"[green]✓ Extracted instruction for {result_dir.name}[/green]")
    console.print(f"[dim]  Length: {len(instruction)} characters[/dim]")
    
    return True


def main():
    results_dir = RESULTS_DIR
    
    if not results_dir.exists():
        console.print(f"[red]Error: {results_dir} does not exist[/red]")
        sys.exit(1)
    
    console.print("[bold]Extracting instructions from GEPA results...[/bold]\n")
    
    processed = 0
    failed = 0
    
    # Walk through all dated subdirectories
    for date_dir in sorted(results_dir.iterdir()):
        if not date_dir.is_dir():
            continue
        
        console.print(f"\n[cyan]Processing {date_dir.name}...[/cyan]")
        
        # Process each result directory
        for result_dir in sorted(date_dir.iterdir()):
            if not result_dir.is_dir():
                continue
            
            if process_result_dir(result_dir):
                processed += 1
            else:
                failed += 1
    
    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Processed: [green]{processed}[/green]")
    console.print(f"  Failed: [yellow]{failed}[/yellow]")


if __name__ == "__main__":
    main()
