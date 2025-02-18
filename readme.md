# Classifier Template

This includes the [Classifier Adapter](/ClassifierAdapter.py) that communicates with the server, and the [Classifier](/Classifier.py) where the processing code should go.

# Anaconda
To make it easier to manage dependencies, we can use Anaconda. Installation instructions can be found [here](https://docs.anaconda.com/anaconda/install/).

## Setting up spam_detector Conda Environment
- To setup the python environment with the dependencies we'll need, you can use: 
```bash
    conda env create --file environment.yml
```  
Then to activate the environment run:
```bash
    conda activate spam_detector
```

## Activating Conda Environment after setup

Conda documentation on environments can be found [here](https://docs.anaconda.com/working-with-conda/environments/)

To re-activate conda environment after it has been installed, use:
```bash
    conda init # init environment. May need to restart shell/cmd after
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

