# XTR Python - GEPA Optimization Tools

Python tools for testing and running GEPA optimization on extraction tasks.

## Quick Start

### Interactive CLI

```bash
uv run cli.py
```

Features:
- Interactive example set selection
- Visual configuration with preset selection
- Live optimization progress
- Results display with baseline vs optimized scores
- Keyboard navigation (arrow keys, Enter, Escape, q to quit)

### Non-Interactive Mode

```bash
# With presets
uv run python cli.py -e event -n 10 --preset fast|balanced|thorough

# Custom parameters
uv run python cli.py -e event -n 10 -a light -r 3 -b 4 -t 2
```

### Inference CLI

Test compiled GEPA programs on new inputs:

```bash
# Single text input
uv run python infer.py --program results/path/to/optimized_program.json --schema event --text "Meeting tomorrow at 10am"

# Single example file
uv run python infer.py --program optimized_program.json --schema event --example examples/event/conference.toml

# Test example set (with accuracy metrics)
uv run python infer.py --program optimized_program.json --schema event --example-set event

# Batch processing
uv run python infer.py --program optimized_program.json --schema event --batch inputs.jsonl
```

## Example Sets

Available sets: `contact_details`, `event`, or add your own in `./examples/`

Requirements:
- Schema file: `./schemas/<name>.json`
- Example TOML files: `./examples/<name>/*.toml`

## Configuration

### Presets

| Preset       | Auto Mode | Reflection | Eval | Use Case        |
| ------------ | --------- | ---------- | ---- | --------------- |
| **fast**     | light     | 2          | 3    | Development     |
| **balanced** | light     | 3          | 4    | General use     |
| **thorough** | medium    | 5          | 6    | Production      |

### Key Parameters

- **Auto Mode** (-a): Optimization intensity (light/medium/heavy)
- **Reflection Batch** (-r): Examples for prompt reflection
- **Eval Batch** (-b): Examples for evaluation
- **Num Examples** (-n): Training examples (fewer = more exploration)
- **Threads** (-t): Parallel execution

### Environment Variables

Configure via `.env` file (copy from `.env.example`):

```bash
# MLflow tracking (optional)
MLFLOW_URL=http://ubuntuserver:5000

# Teacher model (generates optimized prompts)
TEACHER_API_KEY="not-needed"
TEACHER_MODEL="genaihulk:8080/v1"
TEACHER_BASE_URL="gpt-oss-120B"

# Student model (executes extraction tasks)
STUDENT_API_KEY="not-needed"
STUDENT_MODEL="http://localhost:1234/v1"
STUDENT_BASE_URL="qwen3-coder-30b"

# Paths (optional - defaults to repo directories)
XTR_SCHEMAS_DIR=./schemas
XTR_EXAMPLES_DIR=./examples
XTR_OUTPUT_DIR=./results
```

## Testing

Run unit tests:

```bash
uv run python -m unittest discover tests
```

## Scoring Metric

Precision/recall-based F-beta metric with the following components:
- **Base parse score**: 0.2 (valid JSON)
- **Base schema score**: 0.2 (passes schema validation)
- **Field quality**: 0.5 weight (F1.5 score of correct fields)
- **Coverage bonus**: 0.1 weight (recall of expected fields)

Scoring examples:
- **0.0**: JSON parse failure
- **0.16**: Schema validation failed (base parse × 0.8 penalty)
- **0.4**: Valid JSON matching schema (no fields matched)
- **0.4-1.0**: Partial to full field matches
- **1.0**: Exact match

## Development

```bash
# Install dependencies
uv sync

# Add new dependency
uv add <package-name>
```

## Troubleshooting

Verify models are running:
```bash
curl http://genaihulk:8080/v1/models     # Teacher
curl http://localhost:1234/v1/models     # Student
```

Check example files:
```bash
ls ./examples/ ./schemas/
```
# xtr-py
