import os

def create_structure():
    folders = [
        'data/raw',
        'data/processed',
        'notebooks',
        'src/data_gen',
        'src/models',
        'src/utils',
        'tests',
        'outputs/models',
        'outputs/plots'
    ]

    files = {
        'src/__init__.py': '',
        'src/data_gen/kinematics.py': '# Logic for Mandelstam variables and amplitude generation\n',
        'src/models/bcj_classifier.py': '# BCJ identity neural network\n',
        'src/models/klt_regressor.py': '# KLT kernel prediction model\n',
        'requirements.txt': '',
        'README.md': '# DeepDoubleCopy\n',
        '.gitignore': 'data/\noutputs/\n__pycache__/\n.ipynb_checkpoints/\n'
    }

    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"Created folder: {folder}")

    for file_path, content in files.items():
        with open(file_path, 'w') as f:
            f.write(content)
        print(f"Created file: {file_path}")

if __name__ == "__main__":
    create_structure()
    print("\nProject structure initialized successfully.")