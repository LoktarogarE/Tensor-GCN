import torch
from sklearn.metrics import roc_auc_score
import warnings
import numpy as np
warnings.filterwarnings('ignore', category=FutureWarning)


def build_mask_index(mask):
    """Precompute integer indices from a boolean mask for faster repeated access.

    Converting a boolean mask to integer indices allows direct element selection
    via torch.index_select / integer indexing (O(k)) instead of scanning the
    full boolean mask array (O(n)) on every access.
    """
    return torch.nonzero(torch.as_tensor(mask), as_tuple=False).squeeze(1)


def masked_accuracy(preds, labels, index):
    selected_preds = preds.argmax(1)[index]
    selected_labels = labels[index]
    acc = torch.eq(selected_preds, selected_labels).float().mean()
    return acc.item()


def auc_score(y_pred_softmax, y, index):
    np_index = index.numpy()
    y_pred_indexed = y_pred_softmax.numpy()[np_index]
    y_indexed = y.numpy()[np_index]
    auc = roc_auc_score(y_indexed, y_pred_indexed, multi_class='ovr')
    return auc


y_pred = torch.load('y_pred.pt', weights_only=False)
y = torch.load('y.pt', weights_only=False)
test_mask = torch.load('test_mask.pt', weights_only=False)

# Precompute integer index from boolean mask once for reuse
test_index = build_mask_index(test_mask)

print('ACC: ', masked_accuracy(y_pred, y, test_index))
print('AUC: ', auc_score(y_pred, y, test_index))
