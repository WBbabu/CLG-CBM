import os
import sys
import math
import logging
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
import random
import torch
import copy
from copy import deepcopy
import clip
from torch import nn
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader,Dataset
from models.base import BaseLearner
from utils.inc_net import IncrementalNet,PrototypicalNet,Gateway,CLASS_CONCEPT_MATRIX
from utils.toolkit import count_parameters, target2onehot, tensor2numpy
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from utils.data_manager import FeatureDataset

import time
from utils.data_manager import DataManager
from utils.loss_calibration import CPIR, LossCalibration, donor_split, prediction_metrics


def _pa_integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _unit_rows(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("undefined cosine for zero or non-finite vector")
    return rows / norms


def _spherical_run(samples, directions, k, rng, max_iter, tol, empty_counts):
    # On the unit sphere, squared Euclidean distance is 2 * (1 - cosine).
    chosen = [rng.integers(len(samples))]
    nearest = np.full(len(samples), np.inf)
    while len(chosen) < k:
        distance = np.square(directions - directions[chosen[-1]]).sum(axis=1)
        nearest = np.minimum(nearest, distance)
        nearest[chosen] = 0
        if nearest.sum() == 0:
            raise ValueError("fewer distinct input directions than K")
        chosen.append(rng.choice(len(samples), p=nearest / nearest.sum()))
    centers = directions[chosen]
    previous = None
    stop = "max_iter"
    for iteration in range(1, max_iter + 1):
        labels = (directions @ centers.T).argmax(axis=1)
        counts = np.bincount(labels, minlength=k)
        empty = np.flatnonzero(counts == 0)
        empty_counts[0] += len(empty)
        for target in empty:
            donor = counts.argmax()
            if counts[donor] < 2:
                raise ValueError("no eligible donor for empty cluster")
            members = np.flatnonzero(labels == donor)
            moved = members[(directions[members] @ centers[donor]).argmin()]
            labels[moved] = target
            counts[donor] -= 1
            counts[target] += 1
            centers[donor] = _unit_rows(samples[labels == donor].mean(axis=0, keepdims=True))[0]
            centers[target] = directions[moved]
            empty_counts[1] += 1

        means = np.stack([samples[labels == j].mean(axis=0) for j in range(k)])
        updated = _unit_rows(means)
        stable = np.array_equal(labels, previous)
        shift = (1 - (centers * updated).sum(axis=1)).max()
        if stable or (not len(empty) and shift <= tol):
            stop = "labels_stable" if stable else "center_tolerance"
            if stable and len(empty):
                stop = "labels_stable_after_repair"
            break
        previous, centers = labels, updated
    return means, labels, iteration, stop


class Player(BaseLearner):
    # for validation only
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self.loss_calibration = LossCalibration().to(self._device)
        self.cpir_dir = os.path.join("results", "cpir", args["dataset"],
                                     args["prefix"], f"seed_{args['seed']}")
        os.makedirs(self.cpir_dir, exist_ok=False)
        logging.info("MPPA + LOSS-v2 + CPIR enabled")
        self.pa_num_prototypes = _pa_integer(args.get("pa_num_prototypes", 1), "pa_num_prototypes", 1)
        self.local_protos = {}
        if self.pa_num_prototypes > 1:
            self.pa_seed = _pa_integer(args.get("pa_kmeans_seed", args["seed"]), "pa_kmeans_seed", 0)
            self.pa_n_init = _pa_integer(args.get("pa_kmeans_n_init", 10), "pa_kmeans_n_init", 1)
            self.pa_max_iter = _pa_integer(args.get("pa_kmeans_max_iter", 100), "pa_kmeans_max_iter", 1)
            self.pa_tol = float(args.get("pa_kmeans_tol", 1e-4))
            if not np.isfinite(self.pa_tol) or self.pa_tol < 0:
                raise ValueError("pa_kmeans_tol must be finite and nonnegative")
        self._network = PrototypicalNet(args,pretrained=False,device=self._device)
        self._network = self._network.to(self._device)
        self._old_network = None
        self._known_classes,self._total_classes = 0,0
        self.data_manager = DataManager(self.args["dataset"],self.args["shuffle"],self.args["seed"],self.args["init_cls"],self.args["increment"])

        self.bottleneck = None
        self.score_dict,self.bottle_dict = {},{}
        self.gateway = Gateway(self.args,self._device).to(self._device)
        self.pre_protos, self.ori_protos, self.cpt_count, self.proto_dict, self.ori_covs = [],[],[],[],[]
        self.cpt_table = [0]
        self.cpt_counter_pos, self.cpt_counter_neg, self.raw_concepts = [], [], []
        self.attr_dict = {}
        self.names = None
        self.rest_cls = self.data_manager.concept_order
        
    def get_cls_feat(self,cls,features,labels):

        train_feature_dataset = self.data_manager.generate_dataset(range(cls, cls+1),features,labels)
        return train_feature_dataset.features.float()
    
    def _compute_relations(self):
        
        # calculate the similarity matrix of old classes to new classes.
        protos = torch.stack(self.ori_protos[self._known_classes:]).float().to(self._device)
        names_emb = self._network.convnet.encode_text(self.names).float().to(self._device)
        
        protos /= protos.norm(dim=-1, keepdim=True)
        names_emb /= names_emb.norm(dim=-1, keepdim=True)
        
        simi_matrix = names_emb[:self._known_classes] @ protos.T
        self._relations = torch.argmax(simi_matrix, dim=1) + self._known_classes
        self._relations = self._relations.cpu().numpy()
            
    def building_protos(self):
        # prototype construction
        print("building protos...")
        with torch.no_grad():
            train_features,train_labels = self.get_image_embeddings(self.train_loader)
            train_features,train_labels = torch.from_numpy(train_features).float(),torch.from_numpy(train_labels).float()
            for i in range(self._known_classes, self._total_classes):
                index = torch.nonzero(train_labels == i)
                index = index.squeeze()
                class_data = train_features[index]
                cls_mean = class_data.mean(dim=0).to(self._device)
                cls_cov = torch.cov(class_data.t()).to(self._device) + 1e-4* torch.eye(class_data.shape[-1], device=self._device)

                self.ori_protos.append(cls_mean)
                self.ori_covs.append(cls_cov)
                        
    def get_image_embeddings(self, loader, *, return_indices=False):

        with torch.no_grad():
            features = []
            labels = []
            indices = []
            for idx, images, targets in loader:
                if return_indices:
                    indices.append(idx.cpu())
                images, targets = images.to(self._device), targets.to(self._device)
                # images: [batch_size, 3, 224, 224]
                image_features = self._network.extract_vector(images)
                # if self.stage: image_features = self._network.unifier(image_features.float())
                # [batch_size, 768]
                image_features /= image_features.norm(dim=-1, keepdim=True)
                # [batch_size, 768]
                features.append(image_features.cpu())
                labels.append(targets.cpu())
            features = torch.cat(features)
            labels = torch.cat(labels)
        features = np.array(features)
        labels = np.array(labels)

        if return_indices:
            return features, labels, torch.cat(indices).numpy()
        return features,labels
    
    def cluster(self,concept_cls,num_attributes=None):
        # Attributes selection
        self.stage = 0
        attributes, names, counter = self.data_manager.get_attributes(self.args["dataset"].lower(),concept_cls)
        attribute_embeddings = []
        if self.args['dataset'] == 'cub200': prompt = "A photo of {}, a kind of bird."
        elif self.args['dataset'] == 'cifar100': prompt = "A photo of a {}"
        elif self.args['dataset'] == 'flower': prompt = "A photo of {}, a kind of flower."
        elif self.args['dataset'] == 'food': prompt = "A photo of {}, food."
        elif self.args['dataset'] == 'cars': prompt = "A photo of {}, car."
        elif self.args['dataset'] == 'pets': prompt = "A photo of {}, pet."
        elif self.args['dataset'] == 'tinyimagenet': prompt = "A photo of {}."
        elif self.args['dataset'] == 'imagenet100': prompt = "A good photo of {}."
        # extract text features
        for i in range((len(attributes) // self.args["batch_size"]) + 1):
        # Prompting batch by batch
            sub_attributes = attributes[i * self.args["batch_size"]: (i + 1) * self.args["batch_size"]]
            if self.args['model_type'] == 'clip':
                clip_attributes_embeddings = clip.tokenize([self.data_manager.get_prefix(self.args)+ attr for attr in sub_attributes]).to(self._device)
            attribute_embeddings += [embedding.detach().cpu() for embedding in self._network.convnet.encode_text(clip_attributes_embeddings)]
        class_name_embeddings = clip.tokenize([ prompt.format(name) for name in names]).to(self._device)
        
        train_features,train_labels = self.get_image_embeddings(self.train_loader)
        test_features,test_labels = self.get_image_embeddings(self.test_loader)
        attribute_embeddings = torch.stack(attribute_embeddings).float()
        attribute_embeddings = attribute_embeddings / attribute_embeddings.norm(dim=-1, keepdim=True)

        print ("num_attributes: ", attribute_embeddings.shape[0])

        print("Clustering...")
        mu = torch.mean(attribute_embeddings, dim=0)
        sigma_inv = torch.linalg.inv(torch.cov(attribute_embeddings.T))
        configs = {
            'mu': mu,
            'sigma_inv': sigma_inv,
            'mean_distance': np.mean([self.mahalanobis_distance(embed, mu, sigma_inv).cpu() for embed in attribute_embeddings])
        }
        
        out_dim = self._total_classes - self._known_classes
        self.gateway.gate = self.gateway.generate_gate(self.args["linear_model"],input_dim=attribute_embeddings.shape[-1], output_dim=out_dim,num_attributes=attribute_embeddings.shape[0])
        self.gateway = self.gateway.to(self._device)

        # Feature dataloader, construct Learnt Embeddings
        train_score_dataset = FeatureDataset(train_features, train_labels)
        train_loader = DataLoader(train_score_dataset, batch_size=self.args['batch_size'],drop_last=False,shuffle=True,num_workers=self.args["num_workers"])
        test_score_dataset = FeatureDataset(test_features, test_labels)
        test_loader = DataLoader(test_score_dataset, batch_size=self.args['batch_size'],drop_last=False, shuffle=False,num_workers=self.args["num_workers"])

        best_model = self._train(self.gateway,train_loader, test_loader,regularizer='mahalanobis',configs=configs)
        
        centers = best_model[0].weight.detach().cpu().numpy()
        self.gateway.gate = None # reset
        
        selected_idxes = []
        print("select {} attributes out of {}".format(num_attributes, len(attribute_embeddings)))
        for center in centers:
            center = center / torch.tensor(center).norm().numpy()
            distances = np.sum((attribute_embeddings.numpy() - center.reshape(1, -1)) ** 2, axis=1)
            # sorted_idxes = np.argsort(distances)[::-1]
            sorted_idxes = np.argsort(distances)
            for elem in sorted_idxes:
                if elem not in selected_idxes:
                    selected_idxes.append(elem)
                    break
        selected_idxes = np.array(selected_idxes[:num_attributes])
        for j in selected_idxes: self.raw_concepts.append(attributes[j])
        return attribute_embeddings[selected_idxes].clone().detach(), class_name_embeddings.clone().detach()

            
    def after_task(self):
        self._known_classes = self._total_classes
    
    def incremental_train(self):
        
        self._cur_task += 1
        self._total_classes = self._known_classes + self.data_manager.get_task_size(self._cur_task)
        task_size = self._total_classes - self._known_classes
        indice = np.arange(self._known_classes,self._total_classes)
        test_indice = np.arange(0,self._total_classes)

        self.concept_cls = self.data_manager.concept_order[self._known_classes:self._total_classes]
        logging.info('Learning on {}-{}'.format(self._known_classes, self._total_classes))
        # Preparing dataset
        train_dataset = self.data_manager.get_dataset(indice, source='train',mode='train')
        self.train_loader = DataLoader(train_dataset, batch_size=self.args["batch_size"], shuffle=True, num_workers=self.args["num_workers"], pin_memory=True)
        test_dataset = self.data_manager.get_dataset(indice, source='test', mode='test')
        self.test_loader = DataLoader(test_dataset, batch_size=self.args["batch_size"], shuffle=False, num_workers=self.args["num_workers"])
        # Evaluation
        eval_test_dataset = self.data_manager.get_dataset(test_indice, source='test', mode='test')
        self.eval_test_loader = DataLoader(eval_test_dataset, batch_size=self.args["batch_size"], shuffle=False, num_workers=self.args["num_workers"])
        # bottleneck
        self.pool = int(task_size * self.args["pool"])
        # load bottleneck
        attributes_embeddings,class_names = self.cluster(self.concept_cls,self.pool)  

        self.names  = class_names if self.names == None else torch.cat((self.names,class_names),dim=0) 
        self.bottleneck = attributes_embeddings.to(self._device) if self.bottleneck is None else torch.concat((self.bottleneck,attributes_embeddings.to(self._device)),dim=0)
        
        self.bottle_dict[self._cur_task] = self.bottleneck
        self.cpt_table.append(self.bottleneck.shape[0])

        # Building Prototypes
        self.building_protos()
        
        # Building pseudo features
        if self._cur_task: self._compute_relations()
        self._build_feature_set()
        self.train_loader = DataLoader(self._feature_trainset, batch_size=self.args["batch_size"], shuffle=True, num_workers=self.args['num_workers'], pin_memory=True)
        
        self.stage=1
        self._network.update_explainer(self.pool,task_size,bias=False)
        self._network.explainer, self._network.unity = self._train(self._network,self.train_loader,self.test_loader)
        
        self.test_loader = self.eval_test_loader
        
    def mahalanobis_distance(self,x,mu,sigma_inv):
        if self.stage: 
            x -= mu
            mahal = torch.sqrt(x @ sigma_inv @ x.T)
        else: 
            x = x - mu.unsqueeze(0)
            mahal = torch.diag(x @ sigma_inv @ x.T).mean()
        return mahal
    
    def _train(self,model,train_loader,test_loader,regularizer=None,configs=None):
        if self.stage:
            lr = self.args['FB_lr_init'] if self._cur_task == 0 else self.args['FB_lr_inc']
        else: lr = self.args["lr"]
        
        self._epoch_num = self.args["epochs"]
        if self.stage: optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self._network.parameters()),lr=lr,weight_decay=0.0000)
        else: optimizer = torch.optim.Adam(model.gate.parameters(),lr=lr )
        if self.stage and self._known_classes:
            optimizer.add_param_group({"params": self.loss_calibration.parameters()})
        
        scheduler = None
        if self.stage: scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, self.args["milestones"], gamma=0.1, last_epoch=-1)
        best_model, best_acc = self._train_function(model,train_loader, test_loader, optimizer,scheduler,regularizer,configs)
        return best_model
    
    def _train_function(self,model,train_loader,test_loader,optimizer,scheduler=None,regularizer=None,configs=None):  
        model.train()
        loss_function = torch.nn.CrossEntropyLoss().to(self._device)

        last_best_acc, best_acc = None, 0
        if self.stage == 0: epochs = self.args["epochs"]
        elif self._cur_task: epochs = self.args["FB_epoch_inc"]
        else: epochs = self.args["FB_epoch"]
        random_class_order_list = list(range(self._known_classes))
        random.shuffle(random_class_order_list)
        best_model = model
        best_calibration = None
        offset = self._known_classes
        start = time.time()
        for epoch in range(epochs):
            losses,correct,total = 0, 0, 0
            for idx, batch in enumerate(train_loader):
                if self.stage == 0: inputs, targets = batch[0],batch[1]
                else: inputs, targets = batch[1],batch[2]
                inputs = inputs.float().to(self._device)
                targets = targets.long().to(self._device)
                if self.stage: # training CBL & Classifier
                    if self._cur_task>0 and self.args['sg_num']: 
                        sg_inputs, sg_targets = self._sample_gussian(idx,random_class_order_list,self.args['sg_num'])
                        inputs = torch.cat([inputs, sg_inputs], dim=0)
                        targets = torch.cat([targets, sg_targets], dim=0)
                    else: sg_inputs = None

                    logits,CSV = model.forward_explainer(inputs)
                    if self._known_classes:
                        logits, _ = self.loss_calibration(logits, self._known_classes)
                    
                    loss = loss_function(logits,targets) 
                    
                    if self.args['sim']: 
                        loss += self.args['sim'] * self._similiarity_loss(inputs, self.bottleneck, CSV)
                    loss += self._sparse_linear_loss(self._network.unity)
                    
                else: # Learning to search concepts
                    targets -= offset
                    logits = model(inputs)
                    loss = loss_function(logits,targets)
                    loss += self._compute_loss(regularizer,configs)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()
                _,preds = torch.max(logits,dim=1)
                correct += preds.eq(targets.expand_as(preds)).sum()
                total += len(targets)
            if self.stage == 0: end = time.time()
            else: b_end = time.time()
            train_acc = (correct*100 / total)
            if scheduler: scheduler.step()
            if epoch % self.args["print_freq"] == 0 or epoch == epochs - 1: 
                test_accuracy = self._compute_accuracy(model,test_loader,offset) 
                if test_accuracy > best_acc: 
                    best_acc = test_accuracy
                    if self.stage == 0: best_model = copy.deepcopy(model.gate)  
                    else:
                        best_model = [copy.deepcopy(model.explainer), copy.deepcopy(model.unity)]
                        if self._known_classes:
                            best_calibration = copy.deepcopy(self.loss_calibration.state_dict())
                
                logging.info('task: %d, epoch:%d, train loss:%.6f,train accuracy: %.5f,test_accuracy:%.5f'  
                             % (self._cur_task, epoch, losses/len(train_loader), train_acc, test_accuracy))
                if last_best_acc is not None and best_acc == last_best_acc and not self.stage:
                    print("early stop")
                    break
                last_best_acc = best_acc
        if best_calibration is not None:
            self.loss_calibration.load_state_dict(best_calibration)
        return best_model, best_acc
    
    def _similiarity_loss(self, inputs, bottleneck, csv, sg=None, cpt_targets=None):
        # concept alignment
        if len(inputs.shape) > 2: img_feats = self._network.extract_vector(inputs.to(self._device)).float()
        else: img_feats = inputs.float()
        distance_loss = nn.MSELoss()
        if sg is not None: img_feats = torch.cat((img_feats,sg),dim=0).float()
        target_feats = img_feats @ bottleneck.T 

        target_feats, csv = target_feats**3, csv**3
        target_feats = target_feats / torch.norm(target_feats, p=2, dim=0, keepdim=True)
        csv = csv / torch.norm(csv, p=2, dim=0, keepdim=True)
        similarities = torch.sum(csv * target_feats, dim=0)
        
        return -similarities.mean() 
                    
    def _sparse_linear_loss(self,unity):
        weight_mat = torch.cat([unity[i].weight for i in range(len(unity))]).view(self._total_classes,-1)
        lam = 0.001
        alpha = 0.99
        loss = lam * alpha * weight_mat.norm(p=1) + 0.5 * lam * (1-alpha) * (weight_mat**2).sum()
        # loss+=self.gamma * ((self.classifier.weight-self.original_model_weight)**2).sum()+self.gamma*((self.classifier.bias-self.original_model_bias)**2).sum()    
        return loss
                       

    def _sample_gussian(self,batch_id,random_class_order_list,sg_num):
        sg_inputs = []
        sg_targets = []
        
        list_for_one_batch = [random_class_order_list[batch_id*2%len(random_class_order_list)], random_class_order_list[(batch_id*2+1)%len(random_class_order_list)]]
        for i in list_for_one_batch:
            sg_inputs.append(self._sample(self.ori_protos[i], self.ori_covs[i],int(sg_num), shrink=False))
            sg_targets.append(torch.ones(int(sg_num), dtype=torch.long, device=self._device)*i)
        sg_inputs = torch.cat(sg_inputs, dim=0)
        sg_targets = torch.cat(sg_targets, dim=0)
        
        return sg_inputs, sg_targets
            
    def _shrink_cov(self,cov):
        diag_mean = torch.mean(torch.diagonal(cov))
        off_diag = cov.clone()
        off_diag.fill_diagonal_(0.0)
        mask = off_diag != 0.0
        off_diag_mean = (off_diag*mask).sum() / mask.sum()
        iden = torch.eye(cov.shape[0], device=cov.device)
        alpha1 = 1
        alpha2  = 1
        cov_ = cov + (alpha1*diag_mean*iden) + (alpha2*off_diag_mean*(1-iden))
        return cov_
        
    def _sample(self,mean, cov, size, shrink=False):
        vec = torch.randn(size, mean.shape[-1], device=self._device)
        if shrink:
            cov = self._shrink_cov(cov)
        sqrt_cov = torch.linalg.cholesky(cov)
        vec = vec @ sqrt_cov.t()
        vec = vec + mean
        return vec
    
    def _cluster_local_protos(self, class_idx, vectors):
        k = self.pa_num_prototypes
        context = f"PA class={class_idx} K={k}"
        if (vectors.ndim != 2 or len(vectors) < k or not vectors.shape[1]
                or not np.issubdtype(vectors.dtype, np.floating)):
            raise ValueError(f"{context}: invalid feature shape {vectors.shape} or dtype {vectors.dtype}")
        samples = vectors.astype(np.float64, copy=False)
        try:
            directions = _unit_rows(samples)
        except ValueError as exc:
            raise ValueError(f"{context}: {exc}") from exc
        best = None
        best_score = -np.inf
        totals = np.zeros(2, dtype=int)
        for run in range(self.pa_n_init):
            rng = np.random.default_rng(np.random.SeedSequence([self.pa_seed, class_idx, run]))
            empty_counts = np.zeros(2, dtype=int)
            try:
                means, labels, iterations, stop = _spherical_run(
                    samples, directions, k, rng, self.pa_max_iter, self.pa_tol, empty_counts)
                protos = means.astype(vectors.dtype)
                stored = _unit_rows(protos.astype(np.float64))
                if len(np.unique(stored, axis=0)) != k:
                    raise ValueError("duplicate stored prototype directions")
                score = float((directions * stored[labels]).sum())
                if not np.isfinite(score):
                    raise ValueError("non-finite cosine objective")
            except ValueError as exc:
                logging.warning("%s run=%d failed: %s", context, run, exc)
                continue
            finally:
                totals += empty_counts
            if score > best_score:
                best_score = score
                best = protos, labels, run, iterations, stop, empty_counts
        if best is None:
            raise ValueError(f"{context}: all {self.pa_n_init} initializations failed; empty/repairs={totals}")
        protos, labels, run, iterations, stop, empty_counts = best
        counts = np.bincount(labels, minlength=k)
        selected_directions = _unit_rows(protos.astype(np.float64))
        similarities = selected_directions @ selected_directions.T
        max_offdiag_cos = similarities[np.triu_indices(k, k=1)].max()
        logging.info("%s run=%d counts=%s fractions=%s empty/repairs=%s all_runs_empty/repairs=%s "
                     "J=%.12g iterations=%d stop=%s max_offdiag_cos=%.12g", context, run, counts,
                     counts / len(labels), empty_counts, totals, best_score, iterations, stop, max_offdiag_cos)
        return protos, labels

    def _match_local_protos(self, old_idx, new_idx, old, new):
        k = self.pa_num_prototypes
        if old.ndim != 2 or old.shape != new.shape or len(old) != k:
            message = f"PA old={old_idx} new={new_idx} K={k}: incompatible shapes {old.shape}, {new.shape}"
            logging.error(message)
            raise ValueError(message)
        similarity = _unit_rows(old.astype(np.float64)) @ _unit_rows(new.astype(np.float64)).T
        rows, cols = linear_sum_assignment(similarity, maximize=True)
        new_to_old = np.empty(k, dtype=np.intp)
        new_to_old[cols] = rows
        logging.info("PA old=%d new=%d K=%d pairs(old,new,cos)=%s", old_idx, new_idx, k,
                     list(zip(rows.tolist(), cols.tolist(), similarity[rows, cols].tolist())))
        return new_to_old

    def _build_feature_set(self):
        vectors_train = []
        labels_train = []
        new_protos, assignments = {}, {}
        sources = []

        print("constructing pseudo features...")
        for class_idx in range(self._known_classes, self._total_classes):
            data, targets, idx_dataset = self.data_manager.get_dataset(np.arange(class_idx, class_idx+1), source='train', mode='train', ret_data=True)
            idx_loader = DataLoader(idx_dataset, batch_size=self.args["batch_size"], shuffle=False, num_workers=4)
            vectors, labels, local = self.get_image_embeddings(idx_loader, return_indices=True)
            if self._known_classes:
                # DataManager._select preserves original row order within each class.
                rows = np.flatnonzero(self.data_manager._train_targets == class_idx)
                if (not np.array_equal(np.sort(local), np.arange(len(rows)))
                        or not np.all(labels == class_idx)
                        or not np.array_equal(data, np.asarray(self.data_manager._train_data)[rows])):
                    raise RuntimeError("Cannot verify training sample identities")
                sources.append(rows[local])
            vectors_train.append(vectors)
            labels_train.append([class_idx]*len(vectors))
            if self.pa_num_prototypes > 1:
                new_protos[class_idx], assignments[class_idx] = self._cluster_local_protos(class_idx, vectors)

            
        for class_idx in range(0,self._known_classes):
            new_idx = self._relations[class_idx]
            # Both K=1 and K>1 translate donor vectors without reordering rows.
            sources.append(sources[new_idx - self._known_classes])
            if self.pa_num_prototypes == 1:
                vectors_train.append(vectors_train[new_idx-self._known_classes]-self.ori_protos[new_idx].cpu().numpy()+self.ori_protos[class_idx].cpu().numpy())
            else:
                vectors = vectors_train[new_idx-self._known_classes]
                old, new = self.local_protos[class_idx], new_protos[new_idx]
                mapping = self._match_local_protos(class_idx, new_idx, old, new)
                labels = assignments[new_idx]
                offsets = vectors - new[labels]
                pseudo = offsets + old[mapping[labels]].astype(vectors.dtype, copy=False)
                if not np.isfinite(pseudo).all():
                    raise ValueError(f"PA old={class_idx} new={new_idx}: non-finite pseudo features")
                vectors_train.append(pseudo)
                logging.info("PA old=%d new=%d pseudo_count=%d", class_idx, new_idx, len(pseudo))
            labels_train.append([class_idx]*len(vectors_train[-1])) 

        vectors_train = np.concatenate(vectors_train)
        labels_train = np.concatenate(labels_train)
        
        self._feature_trainset = Pesudo_FeatureDataset(vectors_train,labels_train)
        if self._known_classes:
            self._feature_trainset.cpir_rows = donor_split(
                labels_train, self._relations, self._known_classes, self._total_classes,
                np.concatenate(sources), self.data_manager._train_targets)
        self.local_protos.update(new_protos)

    
    def _compute_loss(self,regularizer,configs):
        if regularizer == 'mahalanobis':
            mahalanobis_loss = (self.mahalanobis_distance(self.gateway.gate[0].weight/self.gateway.gate[0].weight.data.norm(dim=-1, keepdim=True), configs['mu'].to(self._device),configs['sigma_inv'].to(self._device)) - configs['mean_distance']) / (configs['mean_distance']**self.args['division_power'])
            return torch.abs(mahalanobis_loss)
        elif regularizer == 'cosine':
            weight = self.gateway.gate[0].weight/self.gateway.gate[0].weight.data.norm(dim=-1, keepdim=True)
            return self.args['lambda'] * torch.sum((weight - configs['mu'].unsqueeze(0).to(self._device)) ** 2, dim=-1).mean()
        else :
            return 0
    
    def _compute_accuracy(self,model,test_loader,offset=None):
        model.eval()
        with torch.no_grad():
            predictions = []
            labels = []
            for idx, batch in enumerate(test_loader):
                results = None
                if self.stage == 0: inputs,targets = batch[0],batch[1]
                else: inputs,targets = batch[1],batch[2]
                inputs = inputs.float().to(self._device)
                if self.stage:
                    logits,CSV = model.forward_explainer(inputs)
                    if self._known_classes:
                        logits, _ = self.loss_calibration(logits, self._known_classes)
                else:
                    logits = model.gate(inputs)
                pred = torch.argmax(logits, dim=-1)
                predictions.append(pred)
                labels.append(targets)
            predictions = torch.cat(predictions)
            labels = torch.cat(labels).to(self._device)
            if self.stage == 0: labels -= offset
        acc = (torch.sum(predictions == labels) / len(predictions) * 100)
        return acc
    
    def _diagnostic_sample_indices(self, loader, local_indices, labels):
        if loader is not self.eval_test_loader:
            raise RuntimeError("Diagnostics must run on eval_test_loader")
        # DataManager concatenates classes in incremental order, retaining test order within each.
        test_targets = np.asarray(self.data_manager._test_targets)
        source_rows = np.concatenate([
            np.flatnonzero(test_targets == cls) for cls in range(self._total_classes)
        ]).astype(np.int64, copy=False)
        if len(source_rows) != len(loader.dataset) or not np.array_equal(
                test_targets[source_rows], loader.dataset.labels):
            raise RuntimeError("Source index mapping does not match evaluation dataset")
        if not np.array_equal(local_indices, np.arange(len(source_rows))):
            raise RuntimeError("Diagnostic sample coverage/order mismatch")
        sample_indices = source_rows[local_indices]
        if not np.array_equal(test_targets[sample_indices], labels):
            raise RuntimeError("Saved sample indices do not match labels")
        return sample_indices

    @torch.no_grad()
    def _fit_cpir(self):
        total, known = self._total_classes, self._known_classes
        if self.pa_num_prototypes == 1:
            centers = torch.stack(self.ori_protos[:total])[:, None, :]
        else:
            centers = torch.from_numpy(np.stack([self.local_protos[c] for c in range(total)]))
        module = CPIR(known, centers.to(self._device))
        dataset = self._feature_trainset
        stats, learn = dataset.cpir_rows
        if not len(stats) or not len(learn):
            module.status = "empty"
            return module

        def collect(rows):
            batches = []
            size = self.args["batch_size"]
            for start in range(0, len(rows), size):
                x = dataset.features[rows[start:start+size]].float().to(self._device)
                raw, _ = self._network.forward_explainer(x)
                v2, _ = self.loss_calibration(raw, known)
                rank = v2.topk(min(self.topk, total), dim=1).indices
                batches.append(module.pairs(x, raw, v2, rank))
            return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}

        # Restore each individual mode, including any frozen BatchNorm modules.
        modes = [(m, m.training) for m in self._network.modules()]
        python_state, numpy_state = random.getstate(), np.random.get_state()
        device = torch.device(self._device)
        devices = [device] if device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                self._network.eval()
                module.fit(collect(stats), collect(learn), dataset.labels[learn].numpy())
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            for m, mode in modes:
                m.training = mode
        logging.info("CPIR task=%d status=%s beta=%g pairs=%d groups=%s",
                     self._cur_task, module.status, module.beta, module.n_pair, module.ready)
        return module

    @torch.no_grad()
    def _eval_cnn(self, loader):
        if loader is not self.eval_test_loader:
            raise RuntimeError("CPIR requires the final evaluation loader")
        known, total = self._known_classes, self._total_classes
        module = self._fit_cpir() if known else None
        batches, predictions = [], []
        for idx, images, labels in loader:
            x = self._network.extract_vector(images.float().to(self._device)).float()
            raw, _ = self._network.forward_explainer(x)
            k = min(self.topk, total)
            raw_rank = torch.topk(raw, k=k, dim=1, largest=True, sorted=True).indices
            if module is None:
                # Task 00 has no old group. Preserve the NPZ schema without scoring prototypes.
                if not torch.isfinite(raw).all():
                    raise ValueError("Nonfinite Task 00 logits")
                v2, delta = raw, raw.new_zeros(len(raw))
                order = raw_rank.cpu().numpy()
                pred = order[:, 0]
                group = np.ones_like(pred)
                zeros = np.zeros(len(raw))
                invalid = np.zeros(len(raw), dtype=bool)
                fields = dict(top1=pred, top2=np.full_like(pred, -1), valid_pair=invalid,
                              can_swap=invalid, flipped=invalid, group_v2=group, group_b=group,
                              M=zeros, Q1=zeros, Q2=zeros, H=zeros, conditional_mean=zeros,
                              E_B=zeros, M_prime=zeros, v2_pred=pred, b_pred=pred,
                              b_adjusted_logits=raw.cpu().numpy())
            else:
                v2, delta = self.loss_calibration(raw, known)
                ranking = v2.topk(k, dim=1).indices
                pair = module.pairs(x, raw, v2, ranking)
                order, fields = module.apply(pair, v2.cpu().numpy(), ranking.cpu().numpy())
            predictions.append(order)
            batches.append(dict(fields, local=idx.cpu().numpy(), labels=labels.cpu().numpy(),
                                raw_logits=raw.cpu().numpy(), v2_logits=v2.cpu().numpy(),
                                raw_pred=raw_rank[:, 0].cpu().numpy(),
                                delta=delta.cpu().numpy()))
        if not batches:
            raise ValueError("Empty evaluation dataset")
        data = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
        y = data['labels']
        indices = self._diagnostic_sample_indices(loader, data.pop('local'), y)
        data.update(sample_indices=indices, task=self._cur_task, known=known, total=total,
                    beta=module.beta if known else 0.,
                    regression_coef=module.coef if known else np.zeros((2, 3)),
                    group_ready=module.ready if known else np.zeros(2, dtype=bool),
                    fit_status=module.status if known else "bypassed",
                    fit_pairs=module.n_pair if known else 0, seed=self.args["seed"],
                    pa_num_prototypes=self.pa_num_prototypes,
                    v2_weights=self.loss_calibration.weights.detach().cpu().numpy())
        filename = os.path.join(self.cpir_dir, f"task_{self._cur_task:03d}.npz")
        with open(filename, "xb") as handle:
            np.savez_compressed(handle, **data)
        before, after = data['v2_pred'] == y, data['b_pred'] == y
        saved = before & (data['raw_pred'] != y)
        report = dict(task=self._cur_task, flips=int(data['flipped'].sum()),
                      protected=int((saved & after).sum()), v2_repairs=int(saved.sum()),
                      v2=prediction_metrics(data['v2_pred'], y, known),
                      b=prediction_metrics(data['b_pred'], y, known))
        for name, mask in [('old', y < known), ('new', y >= known)]:
            report[name] = dict(fixes=int((mask & ~before & after).sum()),
                                harms=int((mask & before & ~after).sum()))
        logging.info("CPIR evaluation %s", json.dumps(report, allow_nan=False))
        return np.concatenate(predictions), y

    def eval_task(self, save_conf=False):
        y_pred, y_true = self._eval_cnn(self.test_loader)
        cnn_accy = self._evaluate(y_pred, y_true)

        if hasattr(self, "_class_means"):
            y_pred, y_true = self._eval_nme(self.test_loader, self._class_means)
            nme_accy = self._evaluate(y_pred, y_true)
        else:
            nme_accy = None

        if save_conf:
            _pred = y_pred.T[0]
            _pred_path = os.path.join(self.args['logfilename'], "pred.npy")
            _target_path = os.path.join(self.args['logfilename'], "target.npy")
            np.save(_pred_path, _pred)
            np.save(_target_path, y_true)

            _save_dir = os.path.join(f"./results/conf_matrix/{self.args['prefix']}")
            os.makedirs(_save_dir, exist_ok=True)
            _save_path = os.path.join(_save_dir, f"{self.args['csv_name']}.csv")
            with open(_save_path, "a+") as f:
                f.write(f"{self.args['time_str']},{self.args['model_name']},{_pred_path},{_target_path} \n")

        return cnn_accy, nme_accy
        
from PIL import Image
class Pesudo_FeatureDataset(Dataset):
    def __init__(self, features, labels, raw=None, use_path=False, trsf=None):
        assert len(features) == len(labels), "Data size error!"
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)
        self.raw = raw
        self.use_path = use_path
        self.trsf = trsf
        
    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feature = self.features[idx]
        label = self.labels[idx]
        if self.raw is not None:
            if self.use_path:
                raw = Image.open(self.raw[idx]).convert("RGB")
                raw = self.trsf(raw)
                # image = self.trsf(pil_loader(self.images[idx]))
            else:
                raw = self.trsf(Image.fromarray(self.raw[idx]))
        
            return idx, feature, label, raw
        else: return idx, feature, label
