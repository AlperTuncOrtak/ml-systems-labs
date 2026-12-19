# Data card: Fashion-MNIST (project)

- **Source:** Zalando Research, `torchvision.datasets.FashionMNIST`. License: MIT.
- **Content:** 70,000 grayscale 28×28 product photos of clothing, 10 classes (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot), 6,000 training images per class.
- **Split used:** official test set (10,000) kept untouched; official training set split with seed 42 into 55,000 train / 5,000 validation.
- **Normalisation:** mean 0.2856, std 0.3527, computed on the training split only (no leakage from validation or test).
- **Quality checks:** 0 exact duplicate images in the training set; 0 test images also appear in train; 0 images with 2+ labels; 0 all-black images. Full report: `results/validation_report.md`.
- **Integrity:** SHA256 of raw arrays and split indices in `results/data_manifest.yaml`.
- **Known limitations:** centred product photos on a plain background, low resolution, grayscale; not representative of real camera photos. Shirt, T-shirt, pullover and coat look alike and cause most errors.
- **Intended use:** benchmarking small on-device classifiers. No personal data.
