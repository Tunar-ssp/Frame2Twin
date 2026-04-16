import os

def merge_python_files(target_path, recursive=True, output_filename="merged_files.txt"):
    if not os.path.exists(target_path):
        print(f"Error: The path '{target_path}' does not exist.")
        return

    with open(output_filename, 'w', encoding='utf-8') as outfile:
        if recursive:
            for root, dirs, files in os.walk(target_path):
                process_files(root, files, target_path, outfile)
        else:
            # Look inside the target_path, not the script's root
            files = [f.name for f in os.scandir(target_path) if f.is_file()]
            process_files(target_path, files, target_path, outfile)

    print(f"Successfully created {output_filename} from {target_path}")

def process_files(root, files, base_dir, outfile):
    for file in files:
        if file.endswith(".py"):
            full_path = os.path.join(root, file)
            relative_path = os.path.relpath(full_path, base_dir)
            
            outfile.write(f"------- {relative_path} ----\n\n")
            try:
                with open(full_path, 'r', encoding='utf-8') as infile:
                    outfile.write(infile.read())
            except Exception as e:
                outfile.write(f"[Error reading file: {e}]")
            outfile.write("\n\n")

if __name__ == "__main__":
    # 1. Define the folder you want to scan
    folder_to_scan = "test_pipeline"
    
    # 2. Pass 'folder_to_scan' as the target_path
    # Set recursive=False to only get files inside 'test-pipeline'
    merge_python_files(target_path=folder_to_scan, recursive=False)