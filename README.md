[![Crates.io](https://img.shields.io/crates/v/inferno-rs.svg)](https://crates.io/crates/inferno-rs)
[![Docs.rs](https://img.shields.io/docsrs/inferno-rs)](https://docs.rs/inferno-rs)
[![Downloads](https://img.shields.io/crates/dv/inferno-rs.svg)](https://crates.io/crates/inferno-rs)

# Inferno

Inferno is an open-source machine learning library for Rust. Use it to work
with tensors on CPUs and NVIDIA GPUs, differentiate tensor computations, and
build neural networks, Gaussian processes (GPs), and variational autoencoders
(VAEs). Inferno is in alpha and its APIs may change.

## Install

With Rust 1.95 or newer, add Inferno to your Cargo project:

```sh
cargo add inferno-rs --rename inferno
```

The default build runs on CPU. Inferno’s model API uses Candle tensors and
layers through `inferno::prelude`.

## Run on NVIDIA GPUs

```sh
cargo add inferno-rs --rename inferno --features cuda
```

With the CUDA toolkit and a compatible NVIDIA driver installed, select GPU 0
with `Device::new_cuda(0)?` and create your model parameters and input tensors
on that device.

| Cargo feature | What it enables |
| --- | --- |
| `cuda` | CUDA support for Candle-based tensor workloads and Inferno’s tensor backend |
| `torch-kernels-cuda` | CUDA plus Inferno’s native C++ bridge for ATen-derived kernels, using cuBLAS and cuDNN |
| `torch-kernels` | The bridge API with stubs that report CUDA is unavailable |

The native bridge also requires a C++17 compiler and cuBLAS and cuDNN
development libraries. The [CUDA guide](src/cuda/README.md) describes the bridge
entry points. The small introductory GP example below is CPU-only.

## Train a model

This example takes one optimizer step toward fitting the line *y = 2x + 1*.

```rust
use inferno::prelude::*;

fn main() -> Result<()> {
    let device = Device::Cpu;
    let mut model = Model::new(&device, |vb| nn::linear(1, 1, vb.pp("output")))?;
    let mut optimizer = model.adam(0.01)?;
    let x = Tensor::new(&[[0f32], [1.]], &device)?;
    let target = x.affine(2., 1.)?;
    model.train();
    let loss = nn::loss::mse(&model.forward(&x)?, &target)?;
    optimizer.backward_step(&loss)?;
    Ok(())
}
```odel components

Curated VAE, GP and stochastic components are available through
`inferno::pandorapurple` (formerly `inferno::rustysecrets`).

| Component | Public entry point | Scope |
| --- | --- | --- |
| Neural model | `inferno::prelude::Model` | Candle layers, registered parameters and optimizers |
| Kernel-space multitask GP | `inferno::models::PandoraGP` | Alias of the existing differentiable GP using kernel-network features and a prepared posterior |
| Spectral VAE | `inferno::models::PandoraVae` | Direct rename of generic `SpectralVae`; `inferno::model::Vae` selects the default components |
| Small exact GP | `inferno::prelude::GaussianProcess` | CPU RBF conditioning with fixed hyperparameters |
| Custom GP | `inferno::gp::ExactGp` | Composable kernels, means and Gaussian observation noise |
| Latent dynamics | `inferno::stochastics`, `inferno::flows` | Langevin and bridge components with caller-supplied objectives |

`PandoraGP` and `PandoraVae` name the existing model components. They add no new
model architecture, fit API, configuration class or checkpoint format.
The GP retains the packed kernel-network feature layout and posterior setup;
it does not accept arbitrary `[n, features]` and `[n, tasks]` training matrices
through a general-purpose `fit` method. `PandoraVae` retains `SpectralVae`'s
generic encoder, Dirichlet and decoder types and its existing construction API.

```sh
cargo run --locked --example notebook_mlp
cargo run --locked --example notebook_gp
cargo run --locked --example vae
cargo run --locked --example custom_gp

```

## Check computations with a LEAN4 kernel (Pudding)

```rust
use inferno::{diagnostics, pudding::{Check, Engine}};
use inferno::prelude::*;

let x = Tensor::new(&[0.25f64, 0.75], &Device::Cpu)?;
let observation = diagnostics::snapshot(&x)?;
let mut checks = Engine::new();
checks.check("finite input", Check::Finite(&observation));
assert!(checks.finish().passed());
```

Pudding is imported directly and re-exported as `inferno::pudding`.
`diagnostics::check_operator` compares a small operator's multiplication against
its dense representation; `check_solution` observes a linear-solve residual.
Snapshots copy values to CPU/f64 and detach from autograd. These diagnostics
produce runtime observations; they do not certify solver correctness or gradients.

## A peak behind the proprietary curtain: Pandora's variational core
inferno::pandora` provides insight into the stable inner core of the Pandora AI alignment daemon. Moreover,
researchers can use this Pandora sub-library to model data science projects with
out-of-the-box variational inference and Gaussian Process models. `inferno::pandora::vae` provides a highly specific implementation of a variational
autoencoder built on the Kumaraswamy beta variational family. `The core library
is intentionally designed similarly to GPyTorch for maximum leverage over mathematical
design, including but not limited to gradient preconditioning, tensor caching and per-epoch
jitter and accuracy settings for approximate Gaussian Process models. Extending this
scope to customised neural preconditioning settings and research implementations is a welcomed area
for open-source contributions.

## Probabilistic ML: Covariance Kernels for Deep and Multitask Variational Gaussian Processes

`inferno::covariance` provides CPU RBF, Matérn 1/2, 3/2 and 5/2, linear,
polynomial, periodic, rational-quadratic, constant and white-noise kernels,
plus sum and product composition. This F64 reference API copies tensor values
and does not preserve gradients. Matérn supports per-feature lengthscales.

`inferno::kernels::standard::Kernel` provides the same families on Candle
F32/F64 tensors with scalar tensor hyperparameters. Inputs and hyperparameters
retain first-order gradients. Matérn uses a zero subgradient at coincident
points; Matérn 1/2 is not differentiable there. White noise compares feature
vectors for equality, including duplicate rows, and has no input derivative.
For independent observation noise, use the likelihood instead.

The legacy neural kernel and differentiable multitask GP remain available.
The newer protected coupling kernel is excluded. Symbolic reductions use tiled
Candle evaluation; generated CUDA/KeOps backends and the Cloud client have been
removed. Default execution follows the same path, while workloads that enabled
generated GPU reductions may run more slowly.

## Development

```sh
python3 tools/check_public_scope.py
python3 tools/check_consumer.py
cargo test --workspace --locked
cargo doc -p inferno-rs --no-deps --locked
```

The external consumer check builds a separate application and exercises the
Candle API and Pudding integration. Vendored Candle licensing and source changes
are documented in [its provenance](vendor/candle/PROVENANCE.md).

See [contributing](CONTRIBUTING.md) and [security reporting](SECURITY.md).

## Examples and documentation

Run these examples from a source checkout.

| Goal | Command |
| --- | --- |
| Train a small neural network | `cargo run --example notebook_mlp` |
| Predict with a small exact GP and an RBF kernel | `cargo run --example notebook_gp` |
| Choose your own GP kernel, mean, and observation noise | `cargo run --example custom_gp` |
| Build a spectral VAE | `cargo run --example vae` |

See the [API reference](https://docs.rs/inferno-rs), [model guide](notebook/README.md),
and [GP development guide](docs/DEVELOPER_GUIDE.md). The
[advanced API guide](docs/PUBLIC_ML.md) covers tensor types and specialized models.
The [Pudding proof guide](proofs/README.md) describes the bundled Lean proofs and
the scope of the Rust runtime checks.

Created by Liam Dziga Douglas Giles. Released under [MPL-2.0](LICENSE).
