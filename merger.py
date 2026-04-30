import os
import argparse

# Updated blacklist for common heavy/compiled types
BLACKLIST_EXTENSIONS = {
    '.safetensors', '.ckpt', '.pyc', '.bin', '.pth', '.weights', 
    '.png', '.jpg', '.jpeg', '.gif', '.mp4', '.exe', '.so', '.dll', '.jpgr'
}

def is_binary(file_path):
    """Check if a file is binary by looking for null bytes in the first 1024 bytes."""
    try:
        with open(file_path, 'rb') as f:
            chunk = f.read(1024)
            return b'\0' in chunk
    except:
        return True # Treat unreadable files as binary/skip them

def merge_files(target_path, recursive=True, output_filename="merged_code.txt", extensions=None, include_all=False):
    if not os.path.exists(target_path):
        print(f"Error: The path '{target_path}' does not exist.")
        return

    if extensions:
        extensions = {ext.lower() if ext.startswith('.') else f'.{ext.lower()}' for ext in extensions}

    count = 0
    with open(output_filename, 'w', encoding='utf-8') as outfile:
        for root, dirs, files in os.walk(target_path):
            if not recursive and root != target_path:
                continue

            for file in files:
                full_path = os.path.join(root, file)
                ext = os.path.splitext(file)[1].lower()
                
                # 1. Skip by explicit extension blacklist
                if ext in BLACKLIST_EXTENSIONS:
                    continue
                
                # 2. Check extension filter (unless 'all' is on)
                should_process = include_all or (extensions and ext in extensions)
                
                if should_process:
                    # 3. CRITICAL: Peek inside to see if it's actually binary data
                    if is_binary(full_path):
                        # print(f"Skipping binary file: {file}") # Optional debug line
                        continue
                        
                    relative_path = os.path.relpath(full_path, target_path)
                    outfile.write(f"--- FILE: {relative_path} ---\n\n")
                    
                    try:
                        with open(full_path, 'r', encoding='utf-8', errors='ignore') as infile:
                            content = infile.read()
                            # Extra safety: double check if content looks like garbage
                            if content.startswith('\x00'):
                                continue
                            outfile.write(content)
                            count += 1
                    except Exception as e:
                        outfile.write(f"[Error reading file: {e}]")
                    
                    outfile.write("\n\n" + "="*50 + "\n\n")

    print(f"Successfully merged {count} text-based files into {output_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge code files into one text file.")
    parser.add_argument("path", help="Target folder")
    parser.add_argument("-r", "--recursive", action="store_true", help="Include all subfolders")
    parser.add_argument("-a", "--all", action="store_true", help="Include all non-binary files")
    parser.add_argument("-e", "--ext", nargs='+', default=['.py', '.sh', '.cpp', '.c', '.h', '.hpp'], 
                        help="Specific extensions to include")
    
    args = parser.parse_args()

    merge_files(
        target_path=args.path,
        recursive=args.recursive,
        extensions=args.ext,
        include_all=args.all
    )