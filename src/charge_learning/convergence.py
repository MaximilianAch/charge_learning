import os

def is_converged(detailed_out_file: str) -> bool:
    if not os.path.exists(detailed_out_file):
        return False

    try:
        with open(detailed_out_file, 'r') as f:
            content = f.read()
            return 'SCC converged' in content
    except:
        return False
