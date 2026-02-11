import os

# Settings
INPUT_FILE = '../raw_data/medicare_data.csv'
BATCH_OUTPUT = '../raw_data/batch_medicare.csv'    # 25M rows for HDFS
STREAM_OUTPUT = '../raw_data/stream_medicare.csv'  # 1M rows for Kafka

# Number of rows to save for the "Live Demo"
STREAM_SIZE = 1_000_000 

print(f"Processing {INPUT_FILE}...")

try:
    with open(INPUT_FILE, 'r', encoding='utf-8', errors='replace') as f_in:
        header = next(f_in) # Read the header line
        
        with open(BATCH_OUTPUT, 'w', encoding='utf-8') as f_batch, \
             open(STREAM_OUTPUT, 'w', encoding='utf-8') as f_stream:
            
            # Write header to both new files
            f_batch.write(header)
            f_stream.write(header)
            
            print("Splitting data... (This will take 1-2 minutes)")
            count = 0
            
            for line in f_in:
                count += 1
                if count <= STREAM_SIZE:
                    f_stream.write(line) # Save first 1M for the Demo
                else:
                    f_batch.write(line)  # Save the rest for Big Data processing
                    
    print(f"Done! \nStream File: {STREAM_SIZE} rows.\nBatch File: {count - STREAM_SIZE} rows.")

except FileNotFoundError:
    print(f"Error: Could not find {INPUT_FILE}. Did you rename your downloaded file?")