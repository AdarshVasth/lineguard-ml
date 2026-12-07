import json
from pathlib import Path
from model import generate,fit,evaluate

if __name__=='__main__':
    out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
    train,metadata=generate();test,_=generate(60,10017,0)
    calibration=fit(train);report,audit=evaluate(calibration,test)
    train.to_csv(out/'training_measurements.csv',index_label='synthetic_row',float_format='%.8f')
    metadata.to_csv(out/'simulation_metadata.csv',index_label='synthetic_row',float_format='%.8f')
    calibration.audit().to_csv(out/'training_audit.csv',index_label='synthetic_row',float_format='%.8f')
    audit.to_csv(out/'test_predictions.csv',index_label='synthetic_row',float_format='%.8f')
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
