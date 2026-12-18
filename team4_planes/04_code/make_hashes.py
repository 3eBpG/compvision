"""
Генератор контрольных сумм SHA-256 для паспортов серий (Команда 4).

Считает:
  - SHA-256 каждого .ply облака точек в 03_clouds_ply/
  - SHA-256 каждой исходной фотографии в 02_raw_photos/<scene>/ (рекурсивно, включая подпапку img/)
  - Сводный SHA-256 всей серии фотографий (для вставки одной строкой в паспорт)
  - Подробные CSV-манифесты и общий файл 01_passports_and_etalon/hashes_summary.txt

Можно запускать из любой рабочей директории:
    python make_hashes.py
"""

import csv
import hashlib
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_DIR = PROJECT_ROOT / "01_passports_and_etalon"

SCENES = {
    "1_corner": {
        "photos_dir": PROJECT_ROOT / "02_raw_photos" / "corner",
        "ply_path": PROJECT_ROOT / "03_clouds_ply" / "corner.ply",
    },
    "2_corridor": {
        "photos_dir": PROJECT_ROOT / "02_raw_photos" / "corridor",
        "ply_path": PROJECT_ROOT / "03_clouds_ply" / "corridor.ply",
    },
    "3_furniture": {
        "photos_dir": PROJECT_ROOT / "02_raw_photos" / "furniture",
        "ply_path": PROJECT_ROOT / "03_clouds_ply" / "Tables.ply",
    },
    "4_furniture_2": {
        "photos_dir": PROJECT_ROOT / "02_raw_photos" / "furniture_2",
        "ply_path": PROJECT_ROOT / "03_clouds_ply" / "116_room.ply",
    },
}

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp", ".tif", ".tiff"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_lines = [
        f"Сводка SHA-256 хэшей (сформировано {datetime.now().strftime('%d.%m.%Y %H:%M')})",
        "=" * 78,
    ]

    for scene, cfg in SCENES.items():
        summary_lines.append(f"\n[Сцена: {scene}]")

        # 1. Хэш облака точек .ply
        ply = cfg["ply_path"]
        if ply.exists():
            ply_hash = sha256_file(ply)
            size_mb = ply.stat().st_size / (1024 * 1024)
            rel_ply = ply.relative_to(PROJECT_ROOT).as_posix()
            summary_lines.append(f"  PLY файл:     {rel_ply} ({size_mb:.2f} МБ)")
            summary_lines.append(f"  PLY SHA-256:  {ply_hash}")
        else:
            summary_lines.append(f"  PLY файл:     НЕ НАЙДЕН ({ply})")

        # 2. Хэши всех фото в папке (рекурсивно) + сводный хэш серии
        pdir = cfg["photos_dir"]
        if pdir.exists():
            photos = sorted(
                p for p in pdir.rglob("*")
                if p.is_file() and p.suffix.lower() in PHOTO_EXTS
            )
            rel_pdir = pdir.relative_to(PROJECT_ROOT).as_posix()
            if not photos:
                summary_lines.append(f"  Фотографии:   0 шт. (папка пуста: {rel_pdir})")
                continue

            series_hasher = hashlib.sha256()
            total_bytes = 0
            manifest_path = OUT_DIR / f"hashes_photos_{scene}.csv"

            with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["file", "size_bytes", "sha256"])
                for p in photos:
                    h = sha256_file(p)
                    sz = p.stat().st_size
                    total_bytes += sz
                    rel_photo = p.relative_to(pdir).as_posix()
                    writer.writerow([rel_photo, sz, h])
                    series_hasher.update(f"{rel_photo}:{h}\n".encode("utf-8"))

            rel_manifest = manifest_path.relative_to(PROJECT_ROOT).as_posix()
            summary_lines.append(
                f"  Фотографии:   {len(photos)} шт. ({total_bytes / (1024 * 1024):.1f} МБ) | папка: {rel_pdir}"
            )
            summary_lines.append(f"  Сводный SHA-256 серии фото: {series_hasher.hexdigest()}")
            summary_lines.append(f"  Подробный манифест:         {rel_manifest}")
        else:
            summary_lines.append(f"  Фотографии:   ПАПКА НЕ НАЙДЕНА ({pdir})")

    out_txt = OUT_DIR / "hashes_summary.txt"
    out_txt.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))
    print(f"\nСохранено в: {out_txt}")


if __name__ == "__main__":
    main()
