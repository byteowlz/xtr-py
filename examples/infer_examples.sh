#!/bin/bash
# Examples of using the inference CLI (infer.py)
# 
# These examples assume you have a compiled program at:
# ~/.local/state/xtr/optimizations/2025-10-29/contact_details_20251029_111150/optimized_program.json

PROGRAM="$HOME/.local/state/xtr/optimizations/2025-10-29/contact_details_20251029_111150/optimized_program.json"

echo "================================================"
echo "Example 1: Test with direct text input"
echo "================================================"
uv run python infer.py \
  --program "$PROGRAM" \
  --schema contact_details \
  --text "Dr. Sarah Johnson, CEO of TechCorp Inc. Email: sarah.johnson@techcorp.com, Phone: +1-555-0123"

echo ""
echo "================================================"
echo "Example 2: Test with a single example file"
echo "================================================"
uv run python infer.py \
  --program "$PROGRAM" \
  --schema contact_details \
  --example examples/contact_details/business_card_1.json

echo ""
echo "================================================"
echo "Example 3: Test all examples from a set"
echo "================================================"
uv run python infer.py \
  --program "$PROGRAM" \
  --schema contact_details \
  --example-set contact_details

echo ""
echo "================================================"
echo "Example 4: Batch inference from JSONL file"
echo "================================================"

# Create a sample JSONL file
cat > /tmp/test_batch.jsonl << 'EOF'
{"input_text": "John Smith, Software Engineer at Acme Corp. john.smith@acme.com, (555) 123-4567"}
{"input_text": "Dr. Emily Chen, PhD - Research Scientist. emily.chen@research.edu, Office: 555-890-1234 ext 42"}
{"input_text": "Michael Brown, VP Sales, Global Industries Inc. m.brown@global-ind.com, Mobile: +1-555-999-8888"}
EOF

uv run python infer.py \
  --program "$PROGRAM" \
  --schema contact_details \
  --batch /tmp/test_batch.jsonl

echo ""
echo "Done! All examples completed."
