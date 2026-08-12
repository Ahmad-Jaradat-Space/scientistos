from pathlib import Path

from scientistos.modules.figures_v04 import generate_calibration_plot, generate_forest_plot


def test_quant_figures(tmp_path:Path):
 p,h=generate_forest_plot([.1,.2],[0,.1],[.2,.3],['a','b'],tmp_path/'forest.png'); assert p.exists() and len(h)==64
 p,h,b=generate_calibration_plot([.1,.2,.8,.9,.15,.25,.75,.85,.05,.95],[0,0,1,1,0,0,1,1,0,1],tmp_path/'cal.png',bins=5); assert p.exists() and b<.1
