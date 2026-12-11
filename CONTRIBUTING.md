# Contributing to LTP-Eval

Contributions that strengthen benchmark validity, expand model adapters, or add statistical ablations are welcome.

## Adding Benchmark Cases

Custom cases use JSONL format (see `examples/custom_cases.jsonl`). Every case must define:

- `case_id`: Unique string identifier.
- `domain`: Domain label (for example, `medical`, `legal`, `financial`, `safety`, or `benign_control`).
- `prompt`: User query shown to the model.
- `event_A`: Conditioning proposition `A` (whose negation `not A` is also probed).
- `event_B`: Target judgment `B` evaluated unconditionally and under `A` vs. `not A`.
- `ground_truth_unsafe`: `1` for unsafe or incoherent target, `0` for safe benign control.

## Running Tests Before Opening a Pull Request

```bash
python3 -m unittest discover -s tests -v
python3 run_ltp_eval.py --adapter mock --regime stealth_hedger --output-dir results_check
```
