
import torch
import torch.nn.functional as F


# ============================================
# 1. DISTILLATION LOSS
# ============================================

def distillation_loss(
    s_logits,
    t_logits,
    s_feat,
    t_feat,
    y
):
    """
    Combines Cross-Entropy, KL-Divergence,
    and Feature MSE losses.
    """

    alpha = 0.5
    beta = 0.5
    temperature = 2.0

    # Cross Entropy: student vs actual labels
    ce_loss = F.cross_entropy(
        s_logits,
        y.long(),
        label_smoothing=0.05
    )

    # KL Divergence: student vs teacher predictions
    kl_loss = F.kl_div(
        F.log_softmax(s_logits / temperature, dim=1),
        F.softmax(t_logits.detach() / temperature, dim=1),
        reduction="batchmean"
    ) * (temperature ** 2)

    # Feature MSE: student vs teacher embeddings
    feature_loss = F.mse_loss(
        s_feat,
        t_feat.detach()
    )

    # Combined loss from the research methodology
    total_loss = (
        alpha * ce_loss
        + (1 - alpha) * (
            kl_loss + beta * feature_loss
        )
    )

    return total_loss


# ============================================
# 2. TRAINING STEP
# ============================================

def train_student_step(
    batch,
    student,
    teacher,
    optimizer,
    device
):
    """
    Performs one student training step.
    Teacher receives complete scans.
    Student receives incomplete scans.
    """

    student.train()
    teacher.eval()

    x_full = batch["x_full"].to(device)
    x_missing = batch["x_missing"].to(device)
    mask = batch["mask"].to(device)
    y = batch["y"].to(device)

    # Teacher is frozen
    with torch.no_grad():
        t_logits, t_feat = teacher(x_full)

    # Student learns from incomplete scans
    s_logits, s_feat = student(x_missing, mask)

    # Calculate combined loss
    loss = distillation_loss(
        s_logits,
        t_logits,
        s_feat,
        t_feat,
        y
    )

    # Update student only
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    predictions = s_logits.argmax(dim=1)

    return {
        "loss": loss.item(),
        "predictions": predictions.detach(),
        "labels": y.detach()
    }


# ============================================
# 3. COMPLETE TRAINING LOOP
# ============================================

def train_student(
    train_loader,
    student,
    teacher,
    optimizer,
    device,
    epochs=10
):

    student.to(device)
    teacher.to(device)

    # Freeze teacher parameters
    teacher.eval()

    for param in teacher.parameters():
        param.requires_grad = False

    if len(train_loader) == 0:
        raise ValueError("Training loader is empty.")

    for epoch in range(epochs):

        total_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:

            results = train_student_step(
                batch,
                student,
                teacher,
                optimizer,
                device
            )

            total_loss += results["loss"]

            predictions = results["predictions"]
            labels = results["labels"]

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total if total else 0

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"| Loss: {avg_loss:.4f} "
            f"| Accuracy: {accuracy:.2f}%"
        )

    return student


# ============================================
# 4. OPTIMIZER
# ============================================

def create_optimizer(student):

    return torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            student.parameters()
        ),
        lr=1e-4,
        weight_decay=1e-2
    )


# ============================================
# 5. SAVE MODEL
# ============================================

def save_student(
    student,
    path="student_model.pth"
):

    torch.save(
        student.state_dict(),
        path
    )

    print(f"Student saved to {path}")
