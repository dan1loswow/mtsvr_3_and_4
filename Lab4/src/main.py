"""Командная строка лабораторной работы №4."""
import argparse
from pathlib import Path
import numpy as np
try:
    from .depth_map_reader import read_depth_map
    from .mesh_builder import build_mesh
    from .mesh_exporter import export_mesh
    from .renderer import render
    from .config_manager import load_config, MODELS
except ImportError:
    from depth_map_reader import read_depth_map
    from mesh_builder import build_mesh
    from mesh_exporter import export_mesh
    from renderer import render
    from config_manager import load_config, MODELS


def main():
    parser=argparse.ArgumentParser(description="Формирование изображения 3D-поверхности из карты глубины")
    parser.add_argument("--config",default="config.json"); parser.add_argument("--all-models",action="store_true",help="Сформировать BMP для всех трёх моделей")
    parser.add_argument("--all-formats",action="store_true",help="Экспортировать геометрию в OBJ, STL и PLY")
    args=parser.parse_args(); cfg=load_config(args.config); base=Path(cfg.pop("_base_dir"))
    inp=Path(cfg["input"]["file_name"]); inp=inp if inp.is_absolute() else base/inp
    depth=read_depth_map(inp,cfg["input"].get("header_format","<ii"),cfg["input"].get("byte_order","little")); mesh=build_mesh(depth,cfg["input"].get("max_depth_jump"))
    out=Path(cfg["output"].get("directory","output")); out=out if out.is_absolute() else base/out; out.mkdir(parents=True,exist_ok=True)
    model_file=cfg["output"].get("file_name","surface.obj"); fmt=cfg["output"].get("format","obj").lower()
    export_mesh(mesh,out/model_file,fmt)
    if args.all_formats:
        for extra_fmt in ("obj", "stl", "ply"):
            if extra_fmt != fmt:
                export_mesh(mesh,out/f"surface.{extra_fmt}",extra_fmt)
    models=MODELS if args.all_models else (cfg["reflection_model"]["type"],)
    for model in models:
        render(mesh,cfg,model,out/f"surface_{model}.bmp")
    zeros=int(np.count_nonzero(depth == 0)); nonzeros=int(np.count_nonzero(depth != 0))
    invalid=int(np.count_nonzero(~np.isfinite(depth)) + np.count_nonzero(depth < 0))
    nz=depth[depth != 0]
    print(f"Размер карты: Height={depth.shape[0]}, Width={depth.shape[1]}")
    if nz.size:
        print(f"Глубина ненулевых значений: min={nz.min():.12g}, max={nz.max():.12g}")
    else:
        print("Ненулевые значения глубины отсутствуют")
    print(f"Нулевых элементов: {zeros}; ненулевых: {nonzeros}; некорректных значений: {invalid}")
    print(f"Вершин: {len(mesh.vertices)}; треугольников: {len(mesh.faces)}; пропущено кандидатов треугольников: {mesh.skipped_triangles}")
    print(f"Экспорт: {out/model_file}" + (", surface.obj, surface.stl, surface.ply" if args.all_formats else ""))
    print(f"BMP: {', '.join('surface_'+m+'.bmp' for m in models)}")


if __name__=="__main__": main()
