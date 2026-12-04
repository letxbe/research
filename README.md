<p><img src="assets/letxbe-logo.png" alt="letxbe.ai" width="220"></p>

# Letxbe Research

[Letxbe](https://www.letxbe.ai/en) is the enterprise-agent platform that
automates and secures regulatory transactions. Letxbe invests in R&D to build
sovereign, frugal AI models specialised for regulated transactions, developed
in-house rather than wrapped around existing APIs.

This repository holds the public part of that research, in **document AI**:
models that read visually rich documents (forms, invoices, multi-page files),
answer questions about them and show where on the page each answer comes from,
so every result stays traceable. It gathers our papers, datasets, models and
the code needed to reproduce published results.

This repository is read-only. We do not accept issues or pull requests here;
see [Contact](#contact) for questions or collaboration.

## Projects

| Project | What it is | Resources | License |
| --- | --- | --- | --- |
| [`bounding-docs`](bounding-docs/) | BoundingDocs, a unified Document QA dataset where every answer is located on the page with a bounding box | [Dataset](https://huggingface.co/datasets/letxbe/BoundingDocs) · [Paper (IJDAR)](https://doi.org/10.1007/s10032-025-00563-5) | CC BY 4.0 |
| [`doc-explainer`](doc-explainer/) | DocExplainer, a document QA pipeline that answers a question and shows the supporting evidence as a bounding box | [Model](https://huggingface.co/letxbe/DocExplainer) · [Paper](https://arxiv.org/abs/2509.10129) | Apache 2.0 |

Models fine-tuned on BoundingDocs are also on Hugging Face:
[qwen2-7b-BoundingDocs-rephrased](https://huggingface.co/letxbe/qwen2-7b-BoundingDocs-rephrased),
[mistral-7b-v03-BoundingDocs-rephrased](https://huggingface.co/letxbe/mistral-7b-v03-BoundingDocs-rephrased).

## Publications

### Language agnostic document key value extraction using Logical Neural Networks
Simone Giovannini, Fabio Coppini, Simone Marinai.
*BEWARE-26 workshop (Bias, Risk, Explainability and the role of Logic and Logic Programming),
co-located with AIxIA 2026*, Perugia, Italy. CEUR Workshop Proceedings, vol. 4332, 2026.
[PDF](https://ceur-ws.org/Vol-4332/paper8.pdf)

Learns first-order logical rules over layout-only predicates (no access to the text)
to find key-value pairs in forms. The rules are interpretable and stay consistent
across the seven languages of XFUND.

```bibtex
@inproceedings{giovannini2026languageagnostic,
  title     = {Language agnostic document key value extraction using Logical Neural Networks},
  author    = {Giovannini, Simone and Coppini, Fabio and Marinai, Simone},
  booktitle = {Proceedings of BEWARE-26 (Bias, Risk, Explainability and the role of Logic and Logic Programming), co-located with AIxIA 2026},
  series    = {CEUR Workshop Proceedings},
  volume    = {4332},
  publisher = {CEUR-WS.org},
  year      = {2026},
  url       = {https://ceur-ws.org/Vol-4332/paper8.pdf}
}
```

### BoundingDocs: a Unified Dataset for Document Question Answering with Spatial Annotations
Simone Giovannini, Fabio Coppini, Andrea Gemelli, Simone Marinai.
*International Journal on Document Analysis and Recognition (IJDAR)*, 29(2), 447–462, 2026
(published online December 2025, open access).
[DOI: 10.1007/s10032-025-00563-5](https://doi.org/10.1007/s10032-025-00563-5) · preprint: [arXiv:2501.03403](https://arxiv.org/abs/2501.03403) · data: [`bounding-docs`](bounding-docs/)

```bibtex
@article{giovannini2026boundingdocs,
  title   = {BoundingDocs: a Unified Dataset for Document Question Answering with Spatial Annotations},
  author  = {Giovannini, Simone and Coppini, Fabio and Gemelli, Andrea and Marinai, Simone},
  journal = {International Journal on Document Analysis and Recognition (IJDAR)},
  volume  = {29},
  number  = {2},
  pages   = {447--462},
  year    = {2026},
  doi     = {10.1007/s10032-025-00563-5},
  url     = {https://doi.org/10.1007/s10032-025-00563-5}
}
```

### Towards Reliable and Interpretable Document Question Answering via VLMs
Alessio Chen, Simone Giovannini, Andrea Gemelli, Fabio Coppini, Simone Marinai. 2025.
[arXiv:2509.10129](https://arxiv.org/abs/2509.10129) · code: [`doc-explainer`](doc-explainer/)

```bibtex
@misc{chen2025reliableinterpretabledocumentquestion,
  title         = {Towards Reliable and Interpretable Document Question Answering via VLMs},
  author        = {Alessio Chen and Simone Giovannini and Andrea Gemelli and Fabio Coppini and Simone Marinai},
  year          = {2025},
  eprint        = {2509.10129},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2509.10129}
}
```

## Collaborations and support

Our papers are written with the [University of Florence](https://www.unifi.it)
(DINFO, Department of Information Engineering).

Letxbe is DeepTech-labelled by Bpifrance and supported by Bpifrance for innovation.

### ELLIOT (Horizon Europe)

Letxbe is a [member of the ELLIOT consortium](https://elliot-ai.eu/consortium/letxbe).
[ELLIOT](https://elliot-ai.eu/), *European Large Open Multi-Modal Foundation Models
for Robust Generalization on Arbitrary Data Streams*, is a four-year Horizon Europe
project building open, trustworthy multimodal foundation models. Letxbe is the
industry partner of its document understanding use case: it adapts ELLIOT's models
to real-world document workflows and brings BoundingDocs as a benchmark to the
project's open evaluation platform,
[elliot-cli](https://github.com/elliot-project/elliot-cli).

<img src="https://upload.wikimedia.org/wikipedia/commons/b/b7/Flag_of_Europe.svg" alt="Flag of the European Union" height="40">

*Funded by the European Union under grant agreement No 101214398. Views and
opinions expressed are however those of the author(s) only and do not
necessarily reflect those of the European Union. Neither the European Union nor
the granting authority can be held responsible for them.*

## Contact

- Email: team [at] letxbe [dot] ai
- Website: [www.letxbe.ai](https://www.letxbe.ai/en) · [research page](https://www.letxbe.ai/en/research)
- LinkedIn: [Letxbe](https://www.linkedin.com/company/letxbe)
- Letxbe, Paris, France

## License

Each project carries its own license, listed in the table above and in its
directory. Anything without a project license falls under the default terms in
[LICENSE](LICENSE): viewing for evaluation and reference only.
