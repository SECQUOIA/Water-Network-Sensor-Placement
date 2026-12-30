import os
import shutil
from pathlib import Path

from src.results_io import results_file_name


def migrate_logs_to_city_folders(logs_dir='logs'):
    """
    Migrate existing log files to city-specific subdirectories.
    Files are named as {city}_{solver}.{extension}, and keep that name (src.results_io.results_file_name)
    in logs/{city}/, where save_results_json writes and load_and_plot_feasibility_from_json reads.

    Raises:
        FileExistsError: If a destination file already exists, before any file is moved.
    """
    logs_path = Path(logs_dir)
    
    if not logs_path.exists():
        print(f"❌ Directory {logs_dir} does not exist")
        return
    
    # Get all files in logs directory
    files = [f for f in logs_path.iterdir() if f.is_file()]
    
    # Group files by city
    cities = set()
    for file in files:
        # Extract city name (first part before underscore)
        parts = file.name.split('_')
        if len(parts) >= 2:
            city = parts[0]
            cities.add(city)
    
    print(f"Found cities: {', '.join(sorted(cities))}\n")

    # Plan every move first. The destination logs/<city>/<city>_<solver>.<ext> is also where
    # save_results_json writes, and shutil.move would silently replace a file already there, so refuse
    # before moving anything if any destination exists or two files would land on the same name.
    moves = {}
    for city in sorted(cities):
        for file in [f for f in files if f.name.startswith(f"{city}_")]:
            # Keep the <city>_<solver> name that saving and loading use
            solver_name, extension = os.path.splitext(file.name[len(f"{city}_"):])
            moves.setdefault(city, []).append((file, logs_path / city / results_file_name(city, solver_name, extension)))
    destinations = [dest for planned in moves.values() for _, dest in planned]
    clashes = sorted({str(dest) for dest in destinations if dest.exists() or destinations.count(dest) > 1})
    if clashes:
        raise FileExistsError(f"refusing to overwrite existing logs: {', '.join(clashes)}")

    # Create city directories and move files
    moved_count = 0
    for city, planned in moves.items():
        city_dir = logs_path / city
        city_dir.mkdir(exist_ok=True)
        print(f"📁 Created/verified directory: {city_dir}")
        for file, dest_path in planned:
            shutil.move(str(file), str(dest_path))
            moved_count += 1
            print(f"  ✓ Moved: {file.name} → {city}/{dest_path.name}")

        print(f"  Total files moved for {city}: {len(planned)}\n")
    
    print(f"✅ Migration complete! Moved {moved_count} files to city-specific folders.")
    
    # Show final structure
    print("\n📂 New directory structure:")
    for city in sorted(cities):
        city_dir = logs_path / city
        city_files = list(city_dir.iterdir())
        print(f"  {city}/ ({len(city_files)} files)")
        for f in sorted(city_files)[:3]:  # Show first 3 files
            print(f"    - {f.name}")
        if len(city_files) > 3:
            print(f"    ... and {len(city_files) - 3} more")

if __name__ == "__main__":
    migrate_logs_to_city_folders()
