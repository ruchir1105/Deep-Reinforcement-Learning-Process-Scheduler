import pyarrow.parquet as pq
import urllib.request
import json

try:
    parquet_file = pq.ParquetFile('google_cluster_2019_100gb_sample.parquet')
    schema = parquet_file.schema
    
    with open('inspect_parquet.txt', 'w') as f:
        f.write("Schema:\n")
        f.write(str(schema) + "\n\n")
        
        f.write("First 5 rows:\n")
        batch = next(parquet_file.iter_batches(batch_size=5))
        df = batch.to_pandas()
        f.write(str(df) + "\n")
except Exception as e:
    with open('inspect_parquet.txt', 'w') as f:
        f.write("Error: " + str(e))
