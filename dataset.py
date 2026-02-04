#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import os
import pickle

import torch
import utils

logging.basicConfig(level=logging.INFO)

UNK = "<unk_token>"
PAD = "<pad_token>"

class BaseSetup(object):
    def __init__(
        self, fp, conv_fp, ids_fp, vocab_fp
    ):
        super().__init__()

        self.fp = fp
        # get all the relevant filepaths
        self.filepaths = {
            "vocab": vocab_fp,
            "conv": conv_fp,
        }

        # set up vocab
        self.vocab = self._create_vocab()

        # convert
        # if not os.path.exists(self.filepaths["conv"]):
        with open(self.fp, "r") as fin, open(
            self.filepaths["conv"], "w"
        ) as fout:
            for line in utils.file_tqdm(fin):
                line = json.loads(line.strip())
                print(json.dumps(self.vocab.convert(line)), file=fout)
        logging.info(
            "Converted dataset to idx and saved to: {}".format(
                self.filepaths["conv"]
            )
        )

        # return dataset
        self.dataset = self._create_dataset(self.filepaths["conv"], ids_fp)
        logging.info("Loaded dataset from {}".format(self.filepaths["conv"]))

    def return_data(self):
        return self.vocab, self.dataset

    def _create_vocab(self):
        raise NotImplementedError("method must be implemented by a subclass.")

    def _create_dataset(self, fp, ids_fp):
        raise NotImplementedError("method must be implemented by a subclass.")


class BaseVocab(object):
    def __init__(self, vocab_fp):
        super().__init__()
        self.unk_token = UNK
        self.pad_token = PAD
        self.pad_idx = None
        self.unk_idx = None

        if not os.path.exists(vocab_fp):
            raise Exception("Get the vocab from generate_vocab.py")

        with open(vocab_fp, "rb") as fin:
            self.idx2vocab = pickle.load(fin)
        logging.info("Loaded vocab from: {}".format(vocab_fp))
        self.vocab2idx = {token: i for i, token in enumerate(self.idx2vocab)}
        self.unk_idx = self.vocab2idx[self.unk_token]
        self.pad_idx = self.vocab2idx[self.pad_token]
        logging.info("Vocab size: {}".format(len(self.idx2vocab)))

    def __len__(self):
        return len(self.idx2vocab)


    def convert(self, line):
        raise NotImplementedError("method must be implemented by a subclass.")


class BaseDataset(torch.utils.data.Dataset):
    def __init__(self, fp, ids_fp):
        super().__init__()
        self.fp = fp
        self.ids_fp = ids_fp
        self._line_pos_dp = list(utils.line_positions(fp))
        self._line_pos_ids = list(utils.line_positions(ids_fp))
        # assert (len(self._line_pos_dp) == len(self._line_pos_ids))

    def __len__(self):
        return len(self._line_pos_dp)

    def __getitem__(self, idx):
        line_pos = self._line_pos_dp[idx]
        with open(self.fp) as f:
            f.seek(line_pos)
            dp_line = f.readline().strip()

        line_pos = self._line_pos_ids[idx]
        with open(self.ids_fp) as f:
            f.seek(line_pos)#找到line_pos所在的位置
            ids_line = f.readline().strip()
        return (json.loads(dp_line), json.loads(ids_line))

    @staticmethod
    def collate(seqs, pad_idx=None):
        raise NotImplementedError("method must be implemented by a subclass.")
