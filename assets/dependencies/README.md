# Native fitting dependency

`smpl-fast-derivatives.tar.bz2` is the original SOMA `psbody.smpl` archive,
supplied by the user and retained unchanged for reproducible MoSh++ setup.
It contains Linux x86-64 CPython 3.7 native extensions. Install it in `moshpp`:

```bash
conda activate moshpp
python tests/setup_environment.py --legacy-fitting \
  --smpl-archive assets/dependencies/smpl-fast-derivatives.tar.bz2
```

Source: https://download.is.tue.mpg.de/download.php?domain=soma&sfile=smpl-fast-derivatives.tar.bz2

Size: 2,127,508 bytes.

SHA-256: `a90586c45121292f5e42340bfd18f1cef5894c7bfbb12f06c51e8d43aa4d66a5`.

The original package remains subject to its upstream license terms.
