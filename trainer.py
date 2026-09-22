"""Training loops for the numeral learnability experiments.

Trimmed from the full research trainer to the single-agent path used in the
paper: a deterministic speaker (identity) feeding an LSTM listener with a
Gaussian output head, trained either by REINFORCE or by supervised regression.

The two-agent emergent-communication loops (training_loop, training_loop_adv)
and their bandit / mutual-information machinery are not used by any experiment
reported in the paper and have been removed.
"""

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

from reward import calculate_reward
from trainer_results import TrainerResults


def _supervised_gaussian_listener_loss(mu, targets, num_range):
    """Mean squared error between the predicted and true number, on [0, 1]."""
    return F.mse_loss(mu.squeeze(), targets.float().squeeze() / float(num_range + 1))


def set_optimizer(listener, lr):
    """The speaker is the identity, so only the listener is optimised."""
    return optim.Adam(listener.parameters(), lr=lr)


def training_loop_speaker_deterministic_listener_gaussian(n_epochs, num_range, speaker, listener, dataloader, lr, test_dataloader=None, scheduler=False, supervised_learning=False, log_every=10):
    results = TrainerResults()
    epochs_accuracies = []
    optimizer_listener = set_optimizer(listener, lr)
    if scheduler:
        scheduler_listener = optim.lr_scheduler.CosineAnnealingLR(optimizer_listener, T_max=20000, eta_min=1e-6)
    
    listener.train()

    # REINFORCE baseline: exponential moving average of the reward
    baseline = 0.0
    baseline_alpha = 0.01  # EMA step for baseline update (per batch)

    if test_dataloader is not None:
        test = True
        test_accuracies = []
    else:
        test = False
    for epoch in range(n_epochs):
        # get batch from dataloader
        epoch_rewards = 0.0
        epoch_accuracies = 0.0
        for batch in dataloader:
            # speaker
            data, targets, lengths = batch
            message = speaker(data, lengths)

            # listener
            mu, sigma = listener(message, lengths, epoch=epoch, tot_epochs=n_epochs)
            if not supervised_learning:
                num_distr = Normal(mu, sigma)
                num_pred = num_distr.sample()
            else:
                num_pred = mu
            # predictions are not clamped: out-of-range ones get zero reward
            num_pred_denorm = torch.round(num_pred * 100.0).long()


            # calculate reward
            rewards = calculate_reward(num_pred_denorm, targets)
            accuracies = (num_pred_denorm == targets).type(torch.float32)
            # --- Advantage / baseline: reduce variance by using (R - baseline)
            adv = rewards - baseline

            # calculate reinforce loss using advantage

            if supervised_learning:
                listener_loss = _supervised_gaussian_listener_loss(mu, targets, num_range)
            else:
                listener_loss = (-num_distr.log_prob(num_pred) * adv).mean() 
     
            
            optimizer_listener.zero_grad()
            listener_loss.backward()
            optimizer_listener.step()
        

            reward_mean = rewards.mean().item()
            # update running baseline (EMA of rewards)
            accuracy_mean = accuracies.mean().item()
            baseline = (1.0 - baseline_alpha) * baseline + baseline_alpha * reward_mean

            epoch_rewards += reward_mean
            epoch_accuracies += accuracy_mean

        if scheduler:
            scheduler_listener.step()

        # epoch averages
        avg_reward = epoch_rewards / len(dataloader)
        avg_accuracy = epoch_accuracies / len(dataloader)

        results.update(avg_reward)
        epochs_accuracies.append(avg_accuracy)

        # test 
        if test:
            test_epoch_accuracies = 0.0
            listener.eval()
            with torch.no_grad():
                for test_batch in test_dataloader:
                    test_data, test_labels, test_lengths = test_batch
                    test_message = speaker(test_data, test_lengths)
                    test_mu, _ = listener(test_message, test_lengths, epoch=epoch, tot_epochs=n_epochs)
                    test_num_pred = torch.round(test_mu * 100.0).long().squeeze()
                    test_accuracies_batch = (test_num_pred == test_labels).type(torch.float32)
                    test_epoch_accuracies += test_accuracies_batch.mean().item()
            test_avg_accuracy = test_epoch_accuracies / len(test_dataloader)
            test_accuracies.append(test_avg_accuracy)
            listener.train()
            if log_every and epoch % log_every == 0:
                print(f"Epoch {epoch}/{n_epochs}, Reward: {avg_reward:.2f}, accuracy: {avg_accuracy:.2f}, test accuracy: {test_avg_accuracy:.2f}")
                print("--------------------")
        else:
            if log_every and epoch % log_every == 0:
                print(f"Epoch {epoch}/{n_epochs}, Reward: {avg_reward:.2f}, accuracy: {avg_accuracy:.2f}")
                print("--------------------")

    return results.rewards, epochs_accuracies, None if not test else test_accuracies
