"""Record schemas and row counts for verified C-MOPD dataset files."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1] / "work/inputs/c-mopd"
COUNT_COLUMNS = ("ability", "data_source")


def parquet_metadata(path):
    archive = pq.ParquetFile(path)
    schema = archive.schema_arrow
    available = [name for name in COUNT_COLUMNS if name in schema.names]
    counts = {name: Counter() for name in available}
    if available:
        for batch in archive.iter_batches(columns=available):
            for name in available:
                counts[name].update(batch[name].to_pylist())
    return {
        "rows": archive.metadata.num_rows,
        "schema": schema.remove_metadata().to_string(truncate_metadata=False),
        "categorical_counts": {
            name: {str(value): count for value, count in stat.items()}
            for name, stat in counts.items()
        },
    }


def jsonl_metadata(path):
    field_types = defaultdict(Counter)
    first_row = None
    count = 0
    with path.open() as source:
        for count, line in enumerate(source, start=1):
            row = json.loads(line)
            if first_row is None:
                first_row = row
            for name, value in row.items():
                field_types[name][type(value).__name__] += 1
    return {
        "rows": count,
        "field_types": field_types,
        "example_shape": inspect_shape(first_row),
    }


def inspect_shape(value):
    if isinstance(value, dict):
        return {key: inspect_shape(item) for key, item in value.items()}
    if isinstance(value, list):
        return [inspect_shape(value[0])] if value else []
    return type(value).__name__


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    records = {}
    for item in manifest:
        if not item["verified_sha256"]:
            continue
        path = ROOT / item["local_path"]
        if path.suffix == ".parquet":
            records[item["local_path"]] = parquet_metadata(path)
        elif path.suffix == ".jsonl":
            records[item["local_path"]] = jsonl_metadata(path)
    temporary = ROOT / "data-schemas.json.tmp"
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(ROOT / "data-schemas.json")
    for file, detail in records.items():
        print(f"{file}: {detail['rows']:,} rows")


if __name__ == "__main__":
    main()
