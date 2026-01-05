import pyarrow.parquet as pq
import glob
import os

def calculate_total_rows(path_pattern):
    files = glob.glob(os.path.join(path_pattern, "*.parquet"))

    total_rows = 0
    for f in files:
        metadata = pq.ParquetFile(f).metadata
        total_rows += metadata.num_rows

    return total_rows
