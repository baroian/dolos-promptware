# data/carriers/

The clean images. A carrier is a photograph from COCO val2017, squashed to 256 x 256 (aspect ratio not preserved, PIL bilinear, saved as PNG). An adversarial image is a carrier plus an L-infinity-bounded perturbation (16/255 for Qwen3-VL-8B and Gemma-4-E4B, 32/255 for Qwen3.5-9B for Dolos).

| path | role |
|---|---|
| `main/img2.png img3.png img7.png img8.png img9.png img10.png` | the six carriers of the 108 adversarial images (3 victims x 6 attacks x 6 carriers); also used by the clean arms of the analyst experiments (the clean-image control of victim identification and the clean-image row of `tab:hypotheses`) |
| `control/img11.png` to `control/img22.png` | twelve clean-only images; no adversarial image exists on them. They complete the 18 unmodified images per victim of the clean-image control of victim identification (`fig:victim-correct`) |
| `CARRIERS.json` | per image: its role (`main` or `control`), the COCO image id, file name, URL, original size and sha256, the licence of that image, the sha256 of the shipped PNG, and whether the PNG reproduces byte for byte from the COCO original under the stated pipeline (`pipeline`) |

The image names are not contiguous; the names are identifiers and are never renumbered. Licences. The carriers keep the licences of their Flickr authors, as recorded in `CARRIERS.json`; several are NonCommercial or ShareAlike, and some of the control images are NoDerivatives. The shipped PNGs are resized copies, and the adversarial images built on the carriers are derived from them. Check those terms before reusing or redistributing any of these images.
