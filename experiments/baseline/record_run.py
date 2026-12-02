from pathlib import Path
import json,logging,sys,time
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
result_path=Path(sys.argv.pop(1))
import torch
from datasets.AudiosetDataset import AudiosetDataset
from experiments.baseline.audio_overlay import virtual_external_noise
import datasets.corruption_datasets as factory

class BaselineAudioDataset(AudiosetDataset):
    def _wav2fbank(self, audio_path):
        virtual = virtual_external_noise(audio_path, root / "preprocess/noisy_audios")
        if virtual is None:
            return super()._wav2fbank(audio_path)
        with virtual:
            return super()._wav2fbank(virtual)

factory.AudiosetDataset = BaselineAudioDataset
from conf import cfg
import test_time
original_accuracy=test_time.get_accuracy
records=[]
class RejectMediaFallback(logging.Handler):
    def emit(self,record):
        text=record.getMessage()
        if "Error loading audio" in text or "Error loading image" in text:
            raise RuntimeError(text)
logging.getLogger("datasets.AudiosetDataset").addHandler(RejectMediaFallback())
def write_result():
    data={"dataset":cfg.CORRUPTION.DATASET,"method":cfg.MODEL.ADAPTATION,"seed":cfg.RNG_SEED,"setting":cfg.SETTING,"batch_size":cfg.TEST.BATCH_SIZE,"num_workers":cfg.TEST.NUM_WORKERS,"mixed_precision":cfg.MIXED_PRECISION,"checkpoint":cfg.MODEL.CKPT_PATH,"rows":records}
    temp=result_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data,indent=2)+"\n");temp.replace(result_path)
def measured(model,data_loader,print_every,device):
    assert device=="cuda" and torch.cuda.is_available()
    assert getattr(model,"observe_batch",None) is None
    def verify(module,inputs,outputs):
        assert isinstance(outputs,torch.Tensor)
        assert outputs.shape[1]==module.num_classes and outputs.shape[0]==inputs[0][0].shape[0]
        assert torch.isfinite(outputs).all().item(),"non-finite prediction"
    handle=model.register_forward_hook(verify)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    try:
        accuracy,n=original_accuracy(model,data_loader,print_every,device)
        torch.cuda.synchronize()
    finally: handle.remove()
    elapsed=time.perf_counter()-started
    classes={"ks50":2466,"vggsound":14046}
    assert n==classes[cfg.CORRUPTION.DATASET]
    correct=int(round(accuracy*n))
    assert abs(correct/n-accuracy)<1e-12
    condition=cfg.CORRUPTION.DOMAIN_SEQUENCE[len(records)]
    row={"corruption":dict(condition),"severity":int(cfg.CORRUPTION.SEVERITY[0]),"samples":n,"correct":correct,"accuracy_percent":accuracy*100,"elapsed_seconds":elapsed,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20}
    records.append(row);write_result()
    print("BASELINE_RESULT "+json.dumps(row),flush=True)
    return accuracy,n
test_time.get_accuracy=measured
test_time.evaluate("Source and DASP baseline on prepared single-modality corruptions")
assert len(records)==len(cfg.CORRUPTION.DOMAIN_SEQUENCE)
write_result()
