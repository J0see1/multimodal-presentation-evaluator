import os

def extract_names():
    # Define the target directory and output file
    target_dir = r"e:\CODE\Programs\SEM 8\Tugas Akhir\multimodal-presentation-evaluator\data\testing-dataset\processed"
    output_file = r"e:\CODE\Programs\SEM 8\Tugas Akhir\multimodal-presentation-evaluator\data\testing-dataset\extracted_names.txt"

    try:
        # Check if directory exists
        if not os.path.exists(target_dir):
            print(f"Directory tidak ditemukan: {target_dir}")
            return

        # Get all entries in the directory
        entries = os.listdir(target_dir)
        
        # Filter only directories (or files) that start with "5027"
        # The prompt says "semua nama file (5027*****_nama)" but they are actually folders in processed
        names = [entry for entry in entries if entry.startswith("5027")]
        
        # Sort the names for better readability
        names.sort()

        # Write to the output file
        with open(output_file, 'w', encoding='utf-8') as f:
            for name in names:
                f.write(f"{name}\n")
                
        print(f"Berhasil mengekstrak {len(names)} nama ke dalam file: {output_file}")
        
    except Exception as e:
        print(f"Terjadi kesalahan: {e}")

if __name__ == "__main__":
    extract_names()
