"""Command-line processing with the same pipeline as Streamlit."""
import argparse
from pathlib import Path
from config import Settings
from src.pipeline import process_recording


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Локальная расшифровка диалога')
    parser.add_argument('source', type=Path)
    parser.add_argument('--model', default='small')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--num-speakers', type=int)
    args = parser.parse_args()
    try:
        _, paths = process_recording(args.source, Settings(model=args.model, device=args.device,
            num_speakers=args.num_speakers), lambda percent, message: print(f'{percent}% {message}', flush=True))
        for extension, path in paths.items():
            print(f'{extension}: {path}')
    except Exception as exc:
        parser.exit(1, f'Ошибка: {exc}\n')
