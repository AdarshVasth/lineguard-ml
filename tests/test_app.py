from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_demo_estimate_custom_fit_and_invalid_csv():
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not a.exception and len(a.metric)==2
    first=a.metric[0].value
    a.slider[0].set_value(1000.).run()
    assert not a.exception and a.metric[0].value!=first and len(a.warning)==1
    a.selectbox[0].set_value('Paste CSV').run()
    assert not a.exception and len(a.text_area)==1 and len(a.metric)==2
    a.text_area[0].set_value('pixels,mm\n0,1').run()
    assert not a.exception and len(a.error)==1 and len(a.metric)==0
