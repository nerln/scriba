# Other people's models

scriba's own terms are in [LICENSE](LICENSE). They do not cover the models it loads: each
one belongs to whoever made it and keeps its own licence. The Python libraries keep theirs
too, and `pip show <name>` says which.

**The one to know about: the model that gives each word its time is for non-commercial use
only in Italian, Spanish, French, German and Vietnamese** (CC BY-NC 4.0). scriba's licence
says "at home or at work", and for those languages the work part does not reach that model.
`scriba settings --set align=false` never loads it: the words are the same, their times are
whisper's and coarser, and a line can go whole to one voice where two people share it.

"Read" says where the licence was read, on 25 December 2026: on the model's own page, or in
the documentation of the installed library that loads it. **Not confirmed** means that
nobody working on scriba has seen a licence for it. This is a reader's summary, not legal
advice: the page of the model is what counts.

## Writing the words

| Model | What scriba uses it for | Licence | Read |
|---|---|---|---|
| [faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | the transcript | MIT, converted from [whisper-large-v3](https://huggingface.co/openai/whisper-large-v3), Apache 2.0 | its page |
| [faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small) | working out the language | MIT, converted from OpenAI's whisper small | its page |
| the voice detector inside the [whisperX](https://github.com/m-bain/whisperX) package | finding where somebody speaks | the package is BSD 2-Clause; for the model file itself, **not confirmed** | the package |
| Punkt, from [NLTK's data](https://www.nltk.org/nltk_data/) | splitting sentences while aligning | **not confirmed** | |

`backend=apple` and `scriba verify` use the speech model that is part of macOS, under
Apple's terms for macOS. `--model` can name another whisper: its page has its licence.

## Telling the voices apart

[speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
by pyannote, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), read on its page.
It is the only model that comes with scriba, as an unmodified copy, and scriba's licence
does not cover it: its authors, licence and citations are in
[ATTRIBUTION.md](scriba/models/community-1/ATTRIBUTION.md). The others come with the
libraries or are downloaded the first time they are needed. Three models are inside it:

| Part | Where it comes from | Licence |
|---|---|---|
| `segmentation` | the same weights as [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0), by pyannote | MIT there, CC BY 4.0 here |
| `embedding` | the same weights as [wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM), from the WeSpeaker toolkit | CC BY 4.0 |
| `plda` | Brno University of Technology | none of its own: the licence of the whole, CC BY 4.0 |

"The same weights" was checked by comparing the tensors of the two files byte by byte.

## Giving each word its time

One model for each language, chosen by whisperX and downloaded the first time a recording in
that language is transcribed.

| Language | Model | Licence | Read |
|---|---|---|---|
| English | [WAV2VEC2_ASR_BASE_960H](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.html) | MIT | torchaudio 2.8 |
| Italian | [VOXPOPULI_ASR_BASE_10K_IT](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.VOXPOPULI_ASR_BASE_10K_IT.html) | **CC BY-NC 4.0, non-commercial only** | torchaudio 2.8 |
| Spanish | [VOXPOPULI_ASR_BASE_10K_ES](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.VOXPOPULI_ASR_BASE_10K_ES.html) | **CC BY-NC 4.0, non-commercial only** | torchaudio 2.8 |
| French | [VOXPOPULI_ASR_BASE_10K_FR](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.VOXPOPULI_ASR_BASE_10K_FR.html) | **CC BY-NC 4.0, non-commercial only** | torchaudio 2.8 |
| German | [VOXPOPULI_ASR_BASE_10K_DE](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.VOXPOPULI_ASR_BASE_10K_DE.html) | **CC BY-NC 4.0, non-commercial only** | torchaudio 2.8 |
| Vietnamese | [nguyenvulebinh/wav2vec2-base-vi-vlsp2020](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vi-vlsp2020) | **CC BY-NC 4.0, non-commercial only** | its page |
| Hebrew | [imvladikon/wav2vec2-xls-r-300m-hebrew](https://huggingface.co/imvladikon/wav2vec2-xls-r-300m-hebrew) | states none | its page |
| Hindi | [theainerd/Wav2Vec2-large-xlsr-hindi](https://huggingface.co/theainerd/Wav2Vec2-large-xlsr-hindi) | states none | its page |
| Croatian | [classla/wav2vec2-xls-r-parlaspeech-hr](https://huggingface.co/classla/wav2vec2-xls-r-parlaspeech-hr) | states none | its page |
| Galician | [ifrz/wav2vec2-large-xlsr-galician](https://huggingface.co/ifrz/wav2vec2-large-xlsr-galician) | states none | its page |

A model that states no licence gives nobody permission in writing.

The rest are nearly all Apache 2.0. Which of them are the exceptions was not written down
when the pages were read, so for each of these the licence is **not confirmed** here, and
its page says it:

| Language | Model |
|---|---|
| Arabic | [jonatasgrosman/wav2vec2-large-xlsr-53-arabic](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-arabic) |
| Basque | [stefan-it/wav2vec2-large-xlsr-53-basque](https://huggingface.co/stefan-it/wav2vec2-large-xlsr-53-basque) |
| Catalan | [softcatala/wav2vec2-large-xlsr-catala](https://huggingface.co/softcatala/wav2vec2-large-xlsr-catala) |
| Chinese | [jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn) |
| Czech | [comodoro/wav2vec2-xls-r-300m-cs-250](https://huggingface.co/comodoro/wav2vec2-xls-r-300m-cs-250) |
| Danish | [saattrupdan/wav2vec2-xls-r-300m-ftspeech](https://huggingface.co/saattrupdan/wav2vec2-xls-r-300m-ftspeech) |
| Dutch | [jonatasgrosman/wav2vec2-large-xlsr-53-dutch](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-dutch) |
| Filipino | [Khalsuu/filipino-wav2vec2-l-xls-r-300m-official](https://huggingface.co/Khalsuu/filipino-wav2vec2-l-xls-r-300m-official) |
| Finnish | [jonatasgrosman/wav2vec2-large-xlsr-53-finnish](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-finnish) |
| Georgian | [xsway/wav2vec2-large-xlsr-georgian](https://huggingface.co/xsway/wav2vec2-large-xlsr-georgian) |
| Greek | [jonatasgrosman/wav2vec2-large-xlsr-53-greek](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-greek) |
| Hungarian | [jonatasgrosman/wav2vec2-large-xlsr-53-hungarian](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-hungarian) |
| Indonesian | [cahya/wav2vec2-large-xlsr-indonesian](https://huggingface.co/cahya/wav2vec2-large-xlsr-indonesian) |
| Japanese | [jonatasgrosman/wav2vec2-large-xlsr-53-japanese](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-japanese) |
| Korean | [kresnik/wav2vec2-large-xlsr-korean](https://huggingface.co/kresnik/wav2vec2-large-xlsr-korean) |
| Latvian | [jimregan/wav2vec2-large-xlsr-latvian-cv](https://huggingface.co/jimregan/wav2vec2-large-xlsr-latvian-cv) |
| Malayalam | [gvs/wav2vec2-large-xlsr-malayalam](https://huggingface.co/gvs/wav2vec2-large-xlsr-malayalam) |
| Norwegian Bokmål | [NbAiLab/nb-wav2vec2-1b-bokmaal-v2](https://huggingface.co/NbAiLab/nb-wav2vec2-1b-bokmaal-v2) |
| Norwegian Nynorsk | [NbAiLab/nb-wav2vec2-1b-nynorsk](https://huggingface.co/NbAiLab/nb-wav2vec2-1b-nynorsk) |
| Persian | [jonatasgrosman/wav2vec2-large-xlsr-53-persian](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-persian) |
| Polish | [jonatasgrosman/wav2vec2-large-xlsr-53-polish](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-polish) |
| Portuguese | [jonatasgrosman/wav2vec2-large-xlsr-53-portuguese](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-portuguese) |
| Romanian | [gigant/romanian-wav2vec2](https://huggingface.co/gigant/romanian-wav2vec2) |
| Russian | [jonatasgrosman/wav2vec2-large-xlsr-53-russian](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-russian) |
| Slovak | [comodoro/wav2vec2-xls-r-300m-sk-cv8](https://huggingface.co/comodoro/wav2vec2-xls-r-300m-sk-cv8) |
| Slovenian | [anton-l/wav2vec2-large-xlsr-53-slovenian](https://huggingface.co/anton-l/wav2vec2-large-xlsr-53-slovenian) |
| Swedish | [KBLab/wav2vec2-large-voxrex-swedish](https://huggingface.co/KBLab/wav2vec2-large-voxrex-swedish) |
| Telugu | [anuragshas/wav2vec2-large-xlsr-53-telugu](https://huggingface.co/anuragshas/wav2vec2-large-xlsr-53-telugu) |
| Turkish | [mpoyraz/wav2vec2-xls-r-300m-cv7-turkish](https://huggingface.co/mpoyraz/wav2vec2-xls-r-300m-cv7-turkish) |
| Ukrainian | [Yehor/wav2vec2-xls-r-300m-uk-with-small-lm](https://huggingface.co/Yehor/wav2vec2-xls-r-300m-uk-with-small-lm) |
| Urdu | [kingabzpro/wav2vec2-large-xls-r-300m-Urdu](https://huggingface.co/kingabzpro/wav2vec2-large-xls-r-300m-Urdu) |

Any other language has no such model: the times are whisper's.

`scriba conversations` writes its summaries with whichever model you have in Ollama, under
that model's licence.
