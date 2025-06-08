# Dynamic Ensemble Selection for Email Spam Detection
### Project 2-2 Security & IOT : NLP in cyber security applications
### Team 15 Collaborators:
- Alexandru Cioc
- Chrystalla Fella
- Maarten Kooij
- Vojtěch Kosatík
- Melina Makri
- Ahmed Mukhtar
- Gvidas Žilinskas

---

This project aims to leverage modern NLP and DES approaches to build a robust and accurate email spam detector.

For intended usage examples, see [examples](/scripts/examples/).

---

# Setup

Our project code is setup to be used as any Python module, with scripts in the [scripts directory](/scripts/) made to train vectorizers, populate pre-made embedding databases for training, etc. This also includes our [experiments](/scripts/experiments/).

To to be able to run these experiments, take the following setup steps to resolve dependencies. 
We provide already trained models used by the DES system as well as pre-trained vectorizers for handling any new input, but if you wish to do so, you can take the optional steps to rebuild necessary databases for training and train the implemented models yourself.

### 1. Anaconda
To manage dependencies, we use Anaconda. Installation instructions can be found [here](https://docs.anaconda.com/anaconda/install/).

#### Setting up spam_detector Conda Environment
- To setup the python environment with the dependencies we'll need, you can use: 
```bash
    conda env create --file environment.yml
```  
Then to activate the environment run:
```bash
    conda activate spam_detector
```

#### Activating Conda Environment after setup

Conda documentation on environments can be found [here](https://docs.anaconda.com/working-with-conda/environments/)

To re-activate conda environment after it has been installed, use:
```bash
    conda activate spam_detector
```
To confirm env activated correctly, you can run:
```bash
    echo $PATH # Linux/MacOS
    echo %PATH% # Windows
```
and the output among other environment variables/binary locations, it should include something like:
```BASH
    /home/user/anaconda3/envs/... # For linux/MacOS

    C:\Users\user\Documents\anaconda3\envs\... # For Windows
```

### 2. Install Project As Module

 This project is setup to be installable as a python module with `pip`. To do so, navigate to the projects root directory and run:

 ```BASH
    conda activate spam_detector # make sure you are in the spam_detector environment

    pip install -e . # installs project as editable module
 ```
 If you intend to use the provided trained models, this is the last step of the setup.

---

 ### (Optional) 3. Setup data for training
 In order to simplify training and make it faster overall, we pre-train vectorizers (also necessary as they are used in the DES ensemble) and populate a local database of vectors the models can use during training without re-doing the lenghty vectorization each time.

 To make your own setup for training, run:
 1. [Vectorizer training](/scripts/training/1_train_vectorizers.py) (They will be saved as .pkl files)
 2. [Training database population with SBERT vectors](/scripts/dataset/1_populate_embeddings_table.py)
 3. [Training database population with Word Count vectors](/scripts/dataset/2_populate_count_vector_table.py)
4. [Split all data into training, DSEL, metafeature, anomaly, and test sets](/src/spam_detector/database/data_split_database_connection.py)

After these setup steps, you should be ready to run classifier training.


### (Optional) 4. Run classifier training
Each classifier uses our automated pipeline to optimize its hyperparameters, gather performance data on the final trained model for quick plotting and saves it to a .pkl file (or other format, as required by model). Each train model instance can then me retrieve from anywhere in the project with `Classifier().load()`.

To run the training, execute the classifier implementation files as scripts. For example:
```BASH
conda activate spam_detector
python3 ..../team15/src/spam_detector/classifier/implementations/LogisticRegression/LogisticRegression.py
```

### (Optional) 5. Run DES FAISS index training
We use [FAISS](https://github.com/facebookresearch/faiss) as the KNN algorithm backend. By default, the environment specifies a CPU FAISS version, but for faster GPU compute KNN search, you can remove FAISS CPU and install a version with GPU bindings.

We inject a pretrained FAISS index when creating the DES ensembles, and if you want to train your own you can run the [index training script](/scripts/training/2_train_faiss_index.py) (after having taken [setup step 3](#optional-3-setup-data-for-training))

### (Optional) 6. Metavoter training

As part of our research, we experimented with a metaclassifier as an alternative to voting approaches like majority voting and weighted voting based on local competency that are typically applied in DES ensembles. This approach is inspired by static ensembles and stacking (also called stacked generalization) in MCS, where a metaclassifier is used to combine the predictions of an ensemble.

To use the metavoter ('meta' setting when choosing mode), they first have to be trained for each version. 

1. First you need to gather the metafeatures of an ensembles outputs on training data. To do so, run [the metafeature extraction script](/scripts/dataset/3_populate_metaclassifier_db.py) with the chosen selection algorithm.
2. Second, you need to train a metavoter for the same selection algorithm you used when gathering metafeatures. To do so, run the [metavoter implementation](/src/spam_detector/classifier/implementations/MetaClassifier/MetaClassifier.py) as a script.
3. Repeat steps 1-2 for each classifier you wish to have support for metavoting. This is necessary as the metavoter needs to learn the patterns of the specific selection algorithm.

---

# Attributions
- This project heavily relies on our own modified version of the [DESLib](https://github.com/scikit-learn-contrib/DESlib) library for implementations of the SOTA DES ensembles.
- Dataset : SpamAssassin Public Corpus. (n.d.). Retrieved from https://spamassassin.apache.org/old/
- Dataset : Klimt, B., & Yang, Y.. The Enron Corpus: a new dataset for email classification research. https://www.cs.cmu.edu/~enron/
- Dataset : TREC 2007 Spam Track. (n.d.). Retrieved from https://trec.nist.gov/data/spam.html