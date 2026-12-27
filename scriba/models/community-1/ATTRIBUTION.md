# speaker-diarization-community-1

The files in this folder are an unmodified copy of
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1),
revision `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee`, by
[pyannote](https://huggingface.co/pyannote). scriba uses them to tell the voices of a
recording apart. pyannote has no part in scriba and does not endorse it.

They are licensed under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/)
([full text](https://creativecommons.org/licenses/by/4.0/legalcode.en)), which also says that
they come as they are, without warranties. scriba's own licence does not cover this folder:
you may copy, share and change these files under CC BY 4.0.

## What each file is

| File | What it is | Licence |
|---|---|---|
| `config.yaml` | how the parts go together | CC BY 4.0, with the rest |
| `segmentation/pytorch_model.bin` | who speaks when, a few seconds at a time. The weights are those of [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) by pyannote, published there under the MIT licence | CC BY 4.0, with the rest |
| `embedding/pytorch_model.bin` | the voice prints. The weights are those of [wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM), from the WeSpeaker toolkit | CC BY 4.0, there too |
| `plda/plda.npz`, `plda/xvec_transform.npz` | how alike two prints are, from Brno University of Technology | none of their own: CC BY 4.0, with the rest |

## Who made it

The page of the model asks for these citations.

Segmentation:

```bibtex
@inproceedings{Plaquet23,
  author={Alexis Plaquet and Hervé Bredin},
  title={{Powerset multi-class cross entropy loss for neural speaker diarization}},
  year=2023,
  booktitle={Proc. INTERSPEECH 2023},
}
```

Voice prints:

```bibtex
@inproceedings{Wang2023,
  title={Wespeaker: A research and production oriented speaker embedding learning toolkit},
  author={Wang, Hongji and Liang, Chengdong and Wang, Shuai and Chen, Zhengyang and Zhang, Binbin and Xiang, Xu and Deng, Yanlei and Qian, Yanmin},
  booktitle={ICASSP 2023, IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={1--5},
  year={2023},
  organization={IEEE}
}
```

Clustering:

```bibtex
@article{Landini2022,
  author={Landini, Federico and Profant, J{\'a}n and Diez, Mireia and Burget, Luk{\'a}{\v{s}}},
  title={{Bayesian HMM clustering of x-vector sequences (VBx) in speaker diarization: theory, implementation and analysis on standard tasks}},
  year={2022},
  journal={Computer Speech \& Language},
}
```

Its page also says: "Training and tuning made possible thanks to GENCI on the Jean Zay
supercomputer."
