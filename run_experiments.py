"""
Comprehensive experiment runner for "Transformers Can Do Bayesian Inference" paper.
Runs 4 key experiments from the paper:
  1. GP Prior Fitting (Figure 3a) - Train PFN on GP prior, compare with exact GP
  2. Ridge Prior Fitting - Train PFN on ridge regression prior
  3. Bayesian NN Prior (Bayesian model comparison) - Train PFN vs MCMC/SVI
  4. Pre-trained Tabular Evaluation - Load pre-trained models, evaluate on real datasets
"""

import sys
import os
import time
import json
import argparse
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import train, Losses
from transformer import TransformerModel
from bar_distribution import BarDistribution, FullSupportBarDistribution, get_bucket_limits
import priors
import encoders
import positional_encodings
from utils import get_cosine_schedule_with_warmup, get_weighted_single_eval_pos_sampler, get_uniform_single_eval_pos_sampler


def experiment_1_gp_prior():
    """
    Experiment 1: GP Prior Fitting (reproduces Figure 3a from the paper).
    Train a PFN on GP prior data, then compare its predictions with exact GP inference.
    """
    print("=" * 80)
    print("EXPERIMENT 1: GP Prior Fitting")
    print("=" * 80)

    # Hyperparameters matching the paper's GP experiment
    hps = {"noise": 0.1, "outputscale": 1.0, "lengthscale": 0.5}
    num_features = 1  # 1D for visualization
    seq_len = 20      # sequence length
    batch_size = 128
    emsize = 128
    nlayers = 3
    nhead = 4
    nhid = 256
    epochs = 30
    steps_per_epoch = 50
    lr = 0.001

    print(f"\nConfig: emsize={emsize}, nlayers={nlayers}, nhead={nhead}, nhid={nhid}")
    print(f"Training: epochs={epochs}, batch_size={batch_size}, seq_len={seq_len}")
    print(f"GP Hyperparameters: {hps}")

    # Loss function: Gaussian NLL
    criterion = nn.GaussianNLLLoss(reduction='none', full=True)

    # Train the PFN
    start_time = time.time()
    total_loss, positional_losses, model = train(
        priors.fast_gp.DataLoader,
        criterion,
        encoders.Linear,
        emsize=emsize,
        nhid=nhid,
        nlayers=nlayers,
        nhead=nhead,
        dropout=0.0,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        batch_size=batch_size,
        bptt=seq_len,
        lr=lr,
        warmup_epochs=epochs // 4,
        y_encoder_generator=encoders.Linear,
        pos_encoder_generator=None,
        single_eval_pos_gen=get_weighted_single_eval_pos_sampler(seq_len),
        extra_prior_kwargs_dict={
            'num_features': num_features,
            'fuse_x_y': False,
            'hyperparameters': hps,
        },
        verbose=True,
    )
    train_time = time.time() - start_time

    print(f"\n--- GP Training Results ---")
    print(f"Final loss: {total_loss:.4f}")
    print(f"Training time: {train_time:.1f}s")

    # Evaluate: Compare PFN vs Exact GP inference
    print("\n--- Evaluating PFN vs Exact GP ---")
    model.eval()

    eval_results = []
    for eval_pos in [5, 10, 15]:
        # Generate test data from GP prior
        x_test, y_test, _ = priors.fast_gp.get_batch(
            batch_size=64, seq_len=seq_len, num_features=num_features,
            device='cpu', hyperparameters=hps
        )

        # PFN prediction
        with torch.no_grad():
            pfn_output = model((x_test, y_test), single_eval_pos=eval_pos)

        pfn_mean = pfn_output[..., 0]
        pfn_var = pfn_output[..., 1].abs()

        # Exact GP prediction
        gp_losses, gp_avg_losses, gp_time = priors.fast_gp.evaluate(
            x_test, y_test, y_test,
            use_mse=False,
            hyperparameters=hps,
            device='cpu',
            start_pos=eval_pos,
            step_size=1
        )

        # PFN NLL
        pfn_nll = nn.GaussianNLLLoss(reduction='none', full=True)
        pfn_losses = pfn_nll(pfn_mean.flatten(), y_test[eval_pos:].flatten(), var=pfn_var.flatten().clamp(min=1e-6))
        pfn_avg_loss = pfn_losses.mean().item()

        gp_avg_loss = gp_avg_losses.mean().item()

        eval_results.append({
            'eval_pos': eval_pos,
            'pfn_nll': pfn_avg_loss,
            'gp_nll': gp_avg_loss,
            'gp_time': gp_time,
        })
        print(f"  eval_pos={eval_pos}: PFN NLL={pfn_avg_loss:.4f}, GP NLL={gp_avg_loss:.4f}")

    return {
        'experiment': 'GP Prior Fitting',
        'final_loss': total_loss,
        'train_time': train_time,
        'eval_results': eval_results,
        'positional_losses': positional_losses if isinstance(positional_losses, list) else positional_losses,
    }


def experiment_2_ridge_prior():
    """
    Experiment 2: Ridge Regression Prior.
    Train PFN with Bar Distribution loss on ridge regression prior.
    """
    print("\n" + "=" * 80)
    print("EXPERIMENT 2: Ridge Regression Prior with Bar Distribution")
    print("=" * 80)

    num_features = 5
    seq_len = 20
    batch_size = 128
    emsize = 128
    nlayers = 3
    nhead = 4
    nhid = 256
    epochs = 30
    steps_per_epoch = 50
    lr = 0.001
    num_buckets = 100
    min_y, max_y = -10.0, 10.0

    print(f"\nConfig: emsize={emsize}, nlayers={nlayers}, nhead={nhead}, nhid={nhid}")
    print(f"Training: epochs={epochs}, batch_size={batch_size}, seq_len={seq_len}")
    print(f"Bar Distribution: num_buckets={num_buckets}, range=[{min_y}, {max_y}]")

    # Bar Distribution loss
    criterion = BarDistribution(borders=get_bucket_limits(num_buckets, full_range=(min_y, max_y)))

    start_time = time.time()
    total_loss, positional_losses, model = train(
        priors.ridge.DataLoader,
        criterion,
        encoders.Linear,
        emsize=emsize,
        nhid=nhid,
        nlayers=nlayers,
        nhead=nhead,
        dropout=0.0,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        batch_size=batch_size,
        bptt=seq_len,
        lr=lr,
        warmup_epochs=epochs // 4,
        y_encoder_generator=encoders.Linear,
        pos_encoder_generator=None,
        single_eval_pos_gen=get_weighted_single_eval_pos_sampler(seq_len),
        extra_prior_kwargs_dict={
            'num_features': num_features,
            'fuse_x_y': False,
        },
        verbose=True,
    )
    train_time = time.time() - start_time

    print(f"\n--- Ridge Training Results ---")
    print(f"Final loss: {total_loss:.4f}")
    print(f"Training time: {train_time:.1f}s")

    # Evaluate
    print("\n--- Evaluating Ridge PFN ---")
    model.eval()

    eval_results = []
    for eval_pos in [5, 10, 15]:
        x_test, y_test, _ = priors.ridge.get_batch(
            batch_size=64, seq_len=seq_len, num_features=num_features, device='cpu'
        )

        # Clamp targets to bar distribution range
        y_clamped = y_test.clamp(min_y + 0.001, max_y - 0.001)

        with torch.no_grad():
            pfn_output = model((x_test, y_clamped), single_eval_pos=eval_pos)

        # Compute mean prediction from bar distribution
        pfn_means = criterion.mean(pfn_output)

        # MSE between PFN mean prediction and actual targets
        mse = nn.MSELoss()(pfn_means.flatten(), y_clamped[eval_pos:].flatten()).item()
        bar_nll = criterion(pfn_output.reshape(-1, criterion.num_bars), y_clamped[eval_pos:].flatten()).mean().item()

        eval_results.append({
            'eval_pos': eval_pos,
            'mse': mse,
            'bar_nll': bar_nll,
        })
        print(f"  eval_pos={eval_pos}: MSE={mse:.4f}, Bar NLL={bar_nll:.4f}")

    return {
        'experiment': 'Ridge Prior with Bar Distribution',
        'final_loss': total_loss,
        'train_time': train_time,
        'eval_results': eval_results,
    }


def experiment_3_bayesian_nn():
    """
    Experiment 3: Bayesian Neural Network Prior (from paper Section 4.2).
    Train PFN on BNN prior for binary classification.
    Compare with SVI inference.
    """
    print("\n" + "=" * 80)
    print("EXPERIMENT 3: Bayesian Neural Network Prior (Classification)")
    print("=" * 80)

    import pyro
    import pyro.distributions as dist
    from pyro.nn import PyroModule, PyroSample
    from pyro.infer.autoguide import AutoDiagonalNormal
    from pyro.infer import SVI, Trace_ELBO, Predictive

    model_spec = {'nlayers': 2, 'embed': 5, 'num_features': 3, 'seq_len': 50}
    device = 'cpu'

    print(f"\nBayesian Model Spec: {model_spec}")

    # Define Bayesian model
    class BayesianModel(PyroModule):
        def __init__(self, model_spec, device='cpu'):
            super().__init__()
            self.device = device
            self.num_features = model_spec['num_features']
            mu = torch.tensor([0.0]).to(self.device)
            sigma = torch.tensor([1.0]).to(self.device)

            self.fc1 = PyroModule[nn.Linear](self.num_features, model_spec['embed'])
            self.fc1.weight = PyroSample(dist.Normal(mu, sigma).expand([model_spec['embed'], self.num_features]).to_event(2))
            self.fc1.bias = PyroSample(dist.Normal(mu, sigma).expand([model_spec['embed']]).to_event(1))

            self.fc2 = PyroModule[nn.Linear](model_spec['embed'], 2)
            self.fc2.weight = PyroSample(dist.Normal(mu, sigma).expand([2, model_spec['embed']]).to_event(2))
            self.fc2.bias = PyroSample(dist.Normal(mu, sigma).expand([2]).to_event(1))

            self.model = torch.nn.Sequential(self.fc1, self.fc2)
            self.to(self.device)

        def forward(self, x=None, y=None, seq_len=1):
            if x is None:
                with pyro.plate("x_plate", seq_len):
                    d_ = dist.Normal(torch.tensor([0.0]).to(self.device), torch.tensor([1.0]).to(self.device)).expand([self.num_features]).to_event(1)
                    x = pyro.sample("x", d_)
            out = self.model(x)
            mu = out.squeeze()
            softmax = torch.nn.Softmax(dim=1)
            with pyro.plate("data", out.shape[0]):
                s = softmax(mu)
                obs = pyro.sample('obs', dist.Categorical(probs=s), obs=y).float()
            return x, obs

    # Generate toy data
    print("Generating toy data from Bayesian model...")
    torch.manual_seed(0)
    test_model = BayesianModel(model_spec, device=device)
    n_samples = 50
    X_list, y_list = [], []
    for _ in range(n_samples):
        X_sample, y_sample = test_model(seq_len=model_spec['seq_len'])
        X_list.append(X_sample)
        y_list.append(y_sample)
    X = torch.stack(X_list, 0)
    y = torch.stack(y_list, 0)
    print(f"Generated data: X shape={X.shape}, y shape={y.shape}")

    # Train PFN on Bayesian prior
    print("\nTraining PFN on Bayesian prior...")
    config = {
        'lr': 2e-5, 'epochs': 30, 'dropout': 0.0, 'emsize': 128,
        'batch_size': 64, 'nlayers': 3, 'num_outputs': 1,
        'num_features': model_spec['num_features'],
        'steps_per_epoch': 50, 'nhead': 4, 'seq_len': model_spec['seq_len'],
        'nhid_factor': 2
    }

    model_generator = lambda: BayesianModel(model_spec, device=device)

    start_time = time.time()
    total_loss, positional_losses, pfn_model = train(
        priors.pyro.DataLoader,
        Losses.bce,
        encoders.Linear,
        emsize=config['emsize'],
        nhead=config['nhead'],
        y_encoder_generator=encoders.Linear,
        pos_encoder_generator=None,
        batch_size=config['batch_size'],
        nlayers=config['nlayers'],
        nhid=config['emsize'] * config['nhid_factor'],
        epochs=config['epochs'],
        warmup_epochs=config['epochs'] // 4,
        bptt=config['seq_len'],
        gpu_device=device,
        dropout=config['dropout'],
        steps_per_epoch=config['steps_per_epoch'],
        single_eval_pos_gen=get_weighted_single_eval_pos_sampler(config['seq_len']),
        extra_prior_kwargs_dict={
            'num_outputs': config['num_outputs'],
            'num_features': config['num_features'],
            'canonical_args': None,
            'fuse_x_y': False,
            'model': model_generator
        },
        lr=config['lr'],
        verbose=True
    )
    pfn_train_time = time.time() - start_time
    print(f"PFN training time: {pfn_train_time:.1f}s, final loss: {total_loss:.4f}")

    # Evaluate PFN
    training_samples_n = 30
    X_sample, y_sample = X.transpose(0, 1), y.transpose(0, 1).float()

    mean = X_sample[:training_samples_n].mean(0)
    std = X_sample[:training_samples_n].std(0) + 1e-6
    X_norm = (X_sample - mean) / std

    pfn_model.eval()
    start_time = time.time()
    with torch.no_grad():
        pfn_output = pfn_model((X_norm, y_sample), single_eval_pos=training_samples_n).squeeze(-1)
    pfn_time = time.time() - start_time

    pfn_pred = torch.sigmoid(pfn_output.float())
    pfn_acc = ((pfn_pred > 0.5) == y_sample[training_samples_n:].bool()).float().mean().item()
    pfn_nll = nn.BCELoss()(pfn_pred.mean(1), y_sample[training_samples_n:].mean(1)).item()

    print(f"\nPFN: Accuracy={pfn_acc:.4f}, NLL={pfn_nll:.4f}, Inference time={pfn_time:.4f}s")

    # Evaluate SVI baseline
    print("\nRunning SVI baseline...")
    X_test = X[:, training_samples_n:]
    y_test = y[:, training_samples_n:]
    X_train = X[:, :training_samples_n]
    y_train = y[:, :training_samples_n]

    svi_nll_list, svi_acc_list = [], []
    num_svi_samples = min(10, n_samples)
    svi_start = time.time()

    for sample_id in range(num_svi_samples):
        model = BayesianModel(model_spec, device=device)
        guide = AutoDiagonalNormal(model).to(device)
        adam = pyro.optim.Adam({"lr": 1e-3})
        svi = SVI(model, guide, adam, loss=Trace_ELBO())
        pyro.clear_param_store()

        for epoch in range(200):
            svi.step(X_train[sample_id], y_train[sample_id])

        predictive = Predictive(model, guide=guide, num_samples=100)
        preds = predictive(X_test[sample_id])
        preds_hard = preds['obs'] > 0.5
        acc = (preds_hard == y_test[sample_id]).float().mean()
        means = preds_hard.float().mean(axis=0)
        nll = nn.BCELoss()(means.float(), y_test[sample_id].float())

        svi_nll_list.append(nll.item())
        svi_acc_list.append(acc.item())

    svi_time = time.time() - svi_start

    svi_mean_acc = np.mean(svi_acc_list)
    svi_mean_nll = np.mean(svi_nll_list)
    print(f"SVI: Accuracy={svi_mean_acc:.4f}, NLL={svi_mean_nll:.4f}, Time={svi_time:.1f}s")

    return {
        'experiment': 'Bayesian NN Prior',
        'pfn_accuracy': pfn_acc,
        'pfn_nll': pfn_nll,
        'pfn_train_time': pfn_train_time,
        'pfn_inference_time': pfn_time,
        'svi_accuracy': svi_mean_acc,
        'svi_nll': svi_mean_nll,
        'svi_time': svi_time,
        'total_loss': total_loss,
    }


def experiment_4_pretrained_tabular():
    """
    Experiment 4: Load pre-trained models and evaluate on real tabular datasets.
    Uses the pre-trained GP and BNN checkpoints.
    """
    print("\n" + "=" * 80)
    print("EXPERIMENT 4: Pre-trained Model Evaluation on Tabular Datasets")
    print("=" * 80)

    from datasets import get_iris, get_2class_iris, get_breast_cancer, get_2class_wine
    from sklearn.metrics import roc_auc_score, accuracy_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV

    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    bptt = 100
    eval_position = 30
    device = 'cpu'

    # Load datasets
    datasets_to_eval = []
    for name, getter in [('iris', get_2class_iris), ('breast_cancer', get_breast_cancer)]:
        try:
            result = getter()
            X, y = result[0], result[1]
            cat_feats = result[2] if len(result) > 2 else []
            if X.shape[0] > bptt:
                datasets_to_eval.append((name, X[:bptt], y[:bptt], cat_feats))
            else:
                datasets_to_eval.append((name, X, y, cat_feats))
            print(f"Loaded {name}: X={X.shape}, y={y.shape}")
        except Exception as e:
            print(f"Could not load {name}: {e}")
            import traceback
            traceback.print_exc()

    if not datasets_to_eval:
        print("No datasets could be loaded. Skipping tabular evaluation.")
        return {'experiment': 'Tabular Evaluation', 'status': 'skipped'}

    # Load pre-trained models
    checkpoint_names = {
        'GP': 'tabular_model_gp.ckpt',
        'BNN': 'tabular_model_bnn.ckpt',
    }

    all_results = {}

    for model_name, ckpt_name in checkpoint_names.items():
        ckpt_path = os.path.join(results_dir, ckpt_name)
        if not os.path.exists(ckpt_path):
            print(f"\nCheckpoint {ckpt_name} not found. Skipping {model_name}.")
            continue

        print(f"\n--- Loading {model_name} model from {ckpt_name} ---")
        try:
            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            # Checkpoint is a tuple of (state_dict, None)
            if isinstance(checkpoint, tuple):
                sd = checkpoint[0]
            else:
                sd = checkpoint

            # Infer architecture from state dict
            emsize = sd['encoder.bias'].shape[0]  # 512
            num_features_in = sd['encoder.weight'].shape[1]  # 60
            n_out = sd['decoder.2.weight'].shape[0]  # 1
            nhid = sd['transformer_encoder.layers.0.linear1.weight'].shape[0]  # 1024
            nhead = emsize // 64  # Following paper convention: nhead = emsize / 64
            nlayers = sum(1 for k in sd if k.endswith('.self_attn.in_proj_weight'))  # 5

            print(f"  Architecture: emsize={emsize}, nlayers={nlayers}, nhead={nhead}, nhid={nhid}, "
                  f"num_features_in={num_features_in}, n_out={n_out}")

            # Reconstruct model
            encoder = encoders.Linear(num_features_in, emsize)
            y_encoder = encoders.Linear(1, emsize)
            pfn_model = TransformerModel(
                encoder=encoder,
                n_out=n_out,
                ninp=emsize,
                nhead=nhead,
                nhid=nhid,
                nlayers=nlayers,
                dropout=0.0,
                y_encoder=y_encoder,
            )
            pfn_model.load_state_dict(sd)
            pfn_model = pfn_model.to(device)
            pfn_model.eval()
            print(f"  {model_name} model loaded successfully")
        except Exception as e:
            print(f"  Failed to load {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

        model_results = {}
        for ds_name, X, y, cat_feats in datasets_to_eval:
            print(f"\n  Evaluating {model_name} on {ds_name}...")
            try:
                # Prepare data
                eval_xs = X.unsqueeze(1).float()
                eval_ys = y.unsqueeze(1).float()

                # Center
                mean = eval_xs[:eval_position].mean(0)
                std = eval_xs[:eval_position].std(0) + 1e-6
                eval_xs_norm = (eval_xs - mean) / std

                # Extend features if needed to match model's expected input dimension
                max_features = eval_xs_norm.shape[-1]
                pfn_input_dim = pfn_model.encoder.weight.shape[1]  # encoder is Linear(num_features, emsize)

                if max_features < pfn_input_dim:
                    pad = torch.zeros(eval_xs_norm.shape[0], eval_xs_norm.shape[1], pfn_input_dim - max_features)
                    eval_xs_norm = torch.cat([eval_xs_norm, pad], -1)

                with torch.no_grad():
                    output = pfn_model((eval_xs_norm, eval_ys), single_eval_pos=eval_position).squeeze(-1)

                pred = torch.sigmoid(output.float()).detach().cpu().numpy().flatten()
                true = eval_ys[eval_position:].cpu().numpy().flatten()

                if len(np.unique(true)) > 1:
                    auc = roc_auc_score(true, pred)
                    acc = accuracy_score(true, pred > 0.5)
                else:
                    auc = float('nan')
                    acc = (pred > 0.5).mean() if true[0] == 1 else 1 - (pred > 0.5).mean()

                model_results[ds_name] = {'auc': float(auc), 'accuracy': float(acc)}
                print(f"    {model_name} on {ds_name}: AUC={auc:.4f}, Acc={acc:.4f}")
            except Exception as e:
                print(f"    Error evaluating {model_name} on {ds_name}: {e}")
                import traceback
                traceback.print_exc()

        all_results[model_name] = model_results

    # Baseline: Logistic Regression
    print("\n--- Running Logistic Regression Baseline ---")
    for ds_name, X, y, cat_feats in datasets_to_eval:
        try:
            X_train = X[:eval_position].numpy()
            y_train = y[:eval_position].numpy().astype(int)
            X_test = X[eval_position:].numpy()
            y_test = y[eval_position:].numpy().astype(int)

            mean_train = X_train.mean(0)
            std_train = X_train.std(0) + 1e-6
            X_train = (X_train - mean_train) / std_train
            X_test = (X_test - mean_train) / std_train

            clf = LogisticRegression(max_iter=500, solver='saga')
            clf.fit(X_train, y_train)
            pred = clf.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, pred) if len(np.unique(y_test)) > 1 else float('nan')
            acc = accuracy_score(y_test, pred > 0.5)

            if 'LogisticRegression' not in all_results:
                all_results['LogisticRegression'] = {}
            all_results['LogisticRegression'][ds_name] = {'auc': float(auc), 'accuracy': float(acc)}
            print(f"  LogReg on {ds_name}: AUC={auc:.4f}, Acc={acc:.4f}")
        except Exception as e:
            print(f"  Error with LogReg on {ds_name}: {e}")

    return {
        'experiment': 'Tabular Evaluation',
        'results': all_results,
    }


def experiment_5_adaptive_bar_distribution():
    """
    Experiment 5: Adaptive Bar Distribution on GP prior.
    Demonstrates the adaptive bucketing approach from the paper.
    """
    print("\n" + "=" * 80)
    print("EXPERIMENT 5: Adaptive Bar Distribution on GP Prior")
    print("=" * 80)

    num_features = 3
    seq_len = 20
    batch_size = 128
    emsize = 128
    nlayers = 3
    nhead = 4
    nhid = 256
    epochs = 30
    steps_per_epoch = 50
    num_buckets = 100

    # Sample y values to determine adaptive bucket limits
    hps = {"noise": 0.1, "outputscale": 1.0, "lengthscale": 0.5}
    dl = priors.fast_gp.DataLoader(num_steps=1, batch_size=batch_size * steps_per_epoch,
                                    seq_len=seq_len, num_features=num_features,
                                    fuse_x_y=False, hyperparameters=hps)
    y_sample = next(iter(dl))[-1]
    print(f"y_sample range: [{y_sample.min():.4f}, {y_sample.max():.4f}]")

    # Create adaptive bar distribution
    borders = get_bucket_limits(num_buckets, ys=y_sample)
    criterion = FullSupportBarDistribution(borders=borders)
    print(f"Adaptive borders: min={borders[0]:.4f}, max={borders[-1]:.4f}, num_buckets={num_buckets}")

    start_time = time.time()
    total_loss, positional_losses, model = train(
        priors.fast_gp.DataLoader,
        criterion,
        encoders.Linear,
        emsize=emsize,
        nhid=nhid,
        nlayers=nlayers,
        nhead=nhead,
        dropout=0.0,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        batch_size=batch_size,
        bptt=seq_len,
        lr=0.001,
        warmup_epochs=epochs // 4,
        y_encoder_generator=encoders.Linear,
        pos_encoder_generator=None,
        single_eval_pos_gen=get_weighted_single_eval_pos_sampler(seq_len),
        extra_prior_kwargs_dict={
            'num_features': num_features,
            'fuse_x_y': False,
            'hyperparameters': hps,
        },
        verbose=True,
    )
    train_time = time.time() - start_time

    print(f"\n--- Adaptive Bar Distribution Results ---")
    print(f"Final loss: {total_loss:.4f}")
    print(f"Training time: {train_time:.1f}s")

    # Evaluate
    model.eval()
    eval_results = []
    for eval_pos in [5, 10, 15]:
        x_test, y_test, _ = priors.fast_gp.get_batch(
            batch_size=64, seq_len=seq_len, num_features=num_features,
            device='cpu', hyperparameters=hps
        )

        with torch.no_grad():
            pfn_output = model((x_test, y_test), single_eval_pos=eval_pos)

        pfn_means = criterion.mean(pfn_output)
        mse = nn.MSELoss()(pfn_means.flatten(), y_test[eval_pos:].flatten()).item()

        eval_results.append({'eval_pos': eval_pos, 'mse': mse})
        print(f"  eval_pos={eval_pos}: MSE={mse:.4f}")

    return {
        'experiment': 'Adaptive Bar Distribution',
        'final_loss': total_loss,
        'train_time': train_time,
        'eval_results': eval_results,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiments', nargs='+', type=int, default=[1, 2, 3, 4, 5],
                        help='Which experiments to run (1-5)')
    args = parser.parse_args()

    all_results = {}
    experiment_funcs = {
        1: experiment_1_gp_prior,
        2: experiment_2_ridge_prior,
        3: experiment_3_bayesian_nn,
        4: experiment_4_pretrained_tabular,
        5: experiment_5_adaptive_bar_distribution,
    }

    for exp_num in args.experiments:
        if exp_num in experiment_funcs:
            try:
                result = experiment_funcs[exp_num]()
                all_results[f'experiment_{exp_num}'] = result
            except Exception as e:
                print(f"\nExperiment {exp_num} failed: {e}")
                import traceback
                traceback.print_exc()
                all_results[f'experiment_{exp_num}'] = {'error': str(e)}

    # Print final summary
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    for name, result in all_results.items():
        print(f"\n{name}:")
        if 'error' in result:
            print(f"  ERROR: {result['error']}")
        else:
            for k, v in result.items():
                if k != 'positional_losses' and not isinstance(v, (list, dict)):
                    print(f"  {k}: {v}")
                elif isinstance(v, dict):
                    print(f"  {k}:")
                    for k2, v2 in v.items():
                        print(f"    {k2}: {v2}")
                elif isinstance(v, list) and len(v) <= 5:
                    print(f"  {k}: {v}")
