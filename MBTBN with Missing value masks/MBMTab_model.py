import torch
import numpy as np
from scipy.special import softmax
from pytorch_tabnet.utils import SparsePredictDataset, PredictDataset, filter_weights
from MBMTab_abstract_model import TabModel
from pytorch_tabnet.multiclass_utils import infer_output_dim, check_output_dim
from torch.utils.data import DataLoader
import scipy

import sys


class TabNetClassifier(TabModel):
    def __post_init__(self):
        super(TabNetClassifier, self).__post_init__()
        self._task = 'classification'
        self._default_loss = torch.nn.functional.cross_entropy
        self._default_metric = 'accuracy'

    def weight_updater(self, weights):
        if isinstance(weights, int):
            return weights
        elif isinstance(weights, dict):
            return {self.target_mapper[key]: value for key, value in weights.items()}
        else:
            return weights

    def prepare_target(self, y):
        return np.vectorize(self.target_mapper.get)(y)

    def compute_loss(self, y_pred, y_true):
        return self.loss_fn(y_pred, y_true)

    def update_fit_params(
        self,
        X_train,
        train_mask,
        y_train,
        eval_set,
        weights,
    ):
        output_dim, train_labels = infer_output_dim(y_train)
        for X, mask, y in eval_set:
            check_output_dim(train_labels, y)
        self.output_dim = output_dim
        self._default_metric = ('auc' if self.output_dim == 2 else 'accuracy')
        self.classes_ = train_labels
        self.target_mapper = {
            class_label: index for index, class_label in enumerate(self.classes_)
        }
        self.preds_mapper = {
            str(index): class_label for index, class_label in enumerate(self.classes_)
        }
        self.updated_weights = self.weight_updater(weights)

    # def stack_batches(self, list_y_true, list_y_score):
    #     y_true = np.hstack(list_y_true)
    #     y_score = np.vstack(list_y_score)
    #     y_score = softmax(y_score, axis=1)
    #     return y_true, y_score


    def stack_batches(self, list_y_true, list_y_score):
        y_true = np.hstack(list_y_true)
        
        if self.n_branches > 1:
            averaged_softmax_scores = []
            for element in list_y_score:
                # print('element: ', type(element), len(element), len(element[0]))
                # for arr in element:
                #     print('arr: ', type(arr), arr.shape)
                softmaxed_arrays = [softmax(arr, axis=1) for arr in element]
                # Calculate the average of these Nb softmaxed arrays
                averaged_softmax = np.mean(softmaxed_arrays, axis=0)
                # Append the averaged softmax array to our list
                averaged_softmax_scores.append(averaged_softmax)
            # Stack all the averaged softmax scores to form the final y_score array
            y_score = np.vstack(averaged_softmax_scores)
        else:
            y_score = np.vstack(list_y_score)
            y_score = softmax(y_score, axis=1)
            
        return y_true, y_score
    
    def predict_func(self, outputs):
        outputs = np.argmax(outputs, axis=1)
        return np.vectorize(self.preds_mapper.get)(outputs.astype(str))

    def predict_proba(self, X, mask):
        self.network.eval()

        if scipy.sparse.issparse(X):
            dataloader = DataLoader(
                SparsePredictDataset(X),
                batch_size=self.batch_size,
                shuffle=False,
            )
            mask_dataloader = DataLoader(
                SparsePredictDataset(mask),
                batch_size=self.batch_size,
                shuffle=False,
            )            
        else:
            dataloader = DataLoader(
                PredictDataset(X),
                batch_size=self.batch_size,
                shuffle=False,
            )
            mask_dataloader = DataLoader(
                PredictDataset(mask),
                batch_size=self.batch_size,
                shuffle=False,
            )

        results = []
        for batch_nb, (data, mask) in enumerate(zip(dataloader, mask_dataloader)):
            data = data.to(self.device).float()
            mask = mask.to(self.device).float()
            output, M_loss = self.network(data, mask, active_branch=-1)
            
            if self.n_branches > 1:
                softmax_predictions = [torch.nn.Softmax(dim=1)(out).cpu().detach().numpy() for out in output]
                predictions = np.mean(softmax_predictions, axis=0)
            else: 
                predictions = torch.nn.Softmax(dim=1)(output).cpu().detach().numpy()

            results.append(predictions)
        res = np.vstack(results)
        return res