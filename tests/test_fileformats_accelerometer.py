"""Confirm full StationXML response works with no optional poles/zeros stage."""
import ast
from pathlib import Path
from types import SimpleNamespace


def test_non_paz_instrument_is_retained():
    source=(Path(__file__).resolve().parents[1]/'BayesISOLA'/'fileformats.py').read_text()
    node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='attach_xml_paz')
    namespace={}
    exec(compile(ast.Module(body=[node],type_ignores=[]),filename='fileformats.py',mode='exec'),namespace)
    def fail_paz():raise AssertionError('get_paz should not be called when the response has no PZ stage')
    class CoefficientsTypeResponseStage: pass
    response=SimpleNamespace(response_stages=[CoefficientsTypeResponseStage()],get_paz=fail_paz)
    inv=SimpleNamespace(get_response=lambda seed,t:response)
    tr=SimpleNamespace(stats=SimpleNamespace(starttime='0'),id='NZ.AAA.20.HNZ')
    namespace['attach_xml_paz']([tr],inventory=inv)
    assert tr.stats.response is response and not hasattr(tr.stats,'paz')
