import subprocess
import sys


def run(module):
    print(f"\n=== {module} ===")
    subprocess.run([sys.executable, "-m", module], check=True)


def main():
    for module in (
        "src.fetch_data",
        "src.features",
        "src.baselines",
        "src.train",
        "src.evaluate",
        "src.quantize",
        "src.export_for_esp32",
    ):
        run(module)


if __name__ == "__main__":
    main()
