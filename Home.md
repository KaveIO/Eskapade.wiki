Welcome to the Eskapade wiki!

Eskapade is a self-learning software framework for typical machine learning problems. The trained algorithms predict real-time data, evaluate the trained models over time and retrain the algorithm.


%TOC%



Where to start?

With examples:

    Data Quality: DecisionEngineDQ
    Machine Learning: DecisionEngineKaggleBNP (static)
    Event streaming: DecisionEngineEventStreaming


Documentation (SECTION TO BE REVIEWED)

See for documentation:

    Analytics Engine: https://github.com/DataAnalyticsOrganization/analytics_engine
    decision engine: https://github.com/DataAnalyticsOrganization/analytics_engine/tree/master/decision_engine/documentation
    prediction engine: https://github.com/DataAnalyticsOrganization/analytics_engine/tree/master/prediction_engine/documentation


Requirements

Currently you need a minimum installation with:

    ROOT5
    Python 2.7.x

To be confirmed:

    ROOT6
    Python 3.x

Use !KaveToolBox (includes Anaconda).


Python package versions

To install minimum required package versions:


pip install -r requirements.txt

Consider using virtualenv


Virtualenv

See http://docs.python-guide.org/en/latest/dev/virtualenvs/, in short: 


pip install virtualenv
cd analyticsengine/
virtualenv venv
source venv/bin/activate
deactivate

To update the list of Python package versions


pip freeze > requirements.txt


ROOT installation

Manual compilation of ROOT (OS X or !Linux). 


# --- see https://root.cern.ch/building-root

cd /Users/gossie/git/
git clone 
cd root
git tag -l
git checkout -b v5-34-36 v5-34-36
mkdir /Users/gossie/root
cd /Users/gossie/root
cmake -Droofit=ON /Users/gossie/git/root/
cmake --build . -- -j8
source /Users/gossie/root/bin/thisroot.sh


%X% ROOT may have difficulties with Anaconda Python (e.g. in !KaveToolBox) - due to library issues. On OS X, for example, you might want to just use Homebrew's Python and compile ROOT from source (using cmake), we do not need all the Anaconda packages anyway. In any case, make sure that you re-compile pyroot and root-numpy by doing a pip install --no-cache-dir pyroot root-bumpy to use the correct root version in ROOTSYS.


Tutorial Decision Engine
Installation

Follow the installation instruction on https://github.com/DataAnalyticsOrganization/analytics_engine/tree/master/decision_engine If you have the KaveToolBox, you don't need to install ROOT, root_numpy and root_pandas because you already have them. For this tutorial, you don't need to install pyspark.

Don't forget to set the environment variables:

$ source setup.sh
Running the decision engine

You can run the full analysis, all chains and link:

~decision_engine$ DecisionEngine.py -L DEBUG macros/ML_example_macro.py

The summary of the process is printed in the output. The summary should show:

    Chain: Data
        Link: LoadData
    Chain: BookingAndTraining
        Link: TMVA_BDT_C_Booker
        Link: SKL_BDT_C_Booker
        Link: TrainerAndOptimizer
    Chain: Validation
        Link: Predictor
    Chain: Plotting

The decision engine has run the code from each link in the summary from top to bottom. For an extensive description of the execution process, see https://gitlab-nl.dna.kpmglab.com/decision-engine/analyticsengine/blob/master/README.md

The LoadData link loads json data from ~/decision_engine/data in memory. By default, the hastie dataset is stored in these json files: http://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_hastie_10_2.html
In the BookingAndTraining Chain the boosted decision tree classifiers from TMVA and SciKit -learn are booked and trained using the in memory training dataset. In the validation chain, these trained algorithms are used to predict the training and test dataset.


Adding ML algorithms

See DecisionEngineAlgorithms.


Plotting

In order to compare the performance of the algorithms we have to do some evaluation or plotting. Add the Plotter link (~decision_engine/links/Plotter.py) in the plotting chain in the macro Test.py.

In the Plotter link you can use the ClassificationReport (~/decision_engine/python/report/ClassificationReport.py) to call some standard plotting functions typically used for machine learning (ROC Curves, etc.). In the execute function of the Plotter Link, add the following line:

report.PlotPredictionDistributions(bins=30)

When you run the decision engine again, the prediction distribution plots are stored in ~/decision_engine/scripts/results/Test/plots/v0/Prediction distributions.
Tweaking

If you are not happy with the chosen machine learning algorithms you can add others in the macro Test.py. To get a list of all supported machine learning algorithms, open ~utils/enums/MachineLearningAlgorithm.py.
Training parameters

When you instantiate a MachineLearningConfiguration in the macro file, the default training parameters are stored in this configuration object. These parameters are printed during the initialization of the MachineLearningBooker link. See your output after running the decision engine. You can adapt these parameters in the macro. For example, if you want to adapt the maximal number of estimators at which boosting is terminated, add the following line in Test.py immediately after instantiation of mlConf4:

mlConf4.Parameters['boost']['n_estimators'] = 700

To get an overview of all parameters, check the python files in ~utils/ml_configuration.

For an example, check the SVMParameterInstance class in ~utils/ml_configuration/TMVASKLSparkParameterInstances.py
Pickling

Once you are done tweaking, you can store the results of each chain in pickle files:

~decision_engine$ DecisionEngine.py -w -L DEBUG macros/ML_example_macro.py

The prediction engine uses these pickle files to load the trained models and uses them to predict new samples real-time.

If running the decision engine takes a long time, you can run one chain as well:

~decision_engine$ DecisionEngine.py -s Name_Chain macros/ML_example_macro.py

This might come in handy when, for example, data pre-processing of your training set takes a long time. In that case, you can run the pre-processing chain over night, store the results in a pickle file and start with the training chain the next day.

Start running the decision engine from a specified chain:

~decision_engine$ DecisionEngine.py -b Name_Chain macros/ML_example_macro.py

Stop running at a specified chain:

~decision_engine$ DecisionEngine.py -e Name_Chain macros/ML_example_macro.py

About the Chain/Link framework

As you have seen, the work method of the decision engine is to run chains of custom code chunks (links). Each chain should have a specific purpose, for example pre-processing incoming data, booking and/or training predictive algorithms, validating these predictive algorithms, evaluating the algorithms. By using this work method, links can be easily reused in future projects.

Some links are provided by default. For example, links used to load data from a json file, book predictive algorithms, predict the training and test data set and produce evaluation metrics. If you want to use your own predictive model you can add your own link. In order to add a link you can generate a link template:

~decision_engine$ make_link python/links MyLink

This creates a skeleton file: ~/python/links/MyLink.py
What to do next?

    Try to do some regression. You can use the SinusDataGenerator link
    Give constructive feedback
    Use the decision engine


Tutorial Prediction Engine (SECTION TO BE REVIEWED)

Description of the Decision Engine !API.


Tutorial jupyter notebook

This section demonstrates how the decision engine can be run and debugged interactively from within a jupyter notebook. Do not forget to set up the DE environment before starting the notebook:


$ cd analyticsengine
$ source setup.sh
$ cd some-working-dir
$ jupyter notebook


Executing the decision engine

To run the decision engine (train/predict/...) adapt the macro and global flags below. 


import logging

from demodels           import logLevels
from demodels           import ConfigObject
from deutils            import deexec

logger = logging.getLogger()

deexec.resetDecisionEngine()

# --- basic config
settings = ConfigObject()
settings['logLevel']              = logLevels['DEBUG']
settings['macro']                 = '/Users/gossie/fdr/analyticsengine/decision_engine/macros/BNPBatchProcessor.py'
settings['version']               = 0

# --- optional running parameters
#settings['beginWithChain']        = startChain
#settings['endWithChain']          = endChain
#settings['resultsDir']            = resultsdir
settings['storeResultsEachChain'] = True

# --- global flags
settings['set_mongo']             = True
settings['set_training']          = True

logger.setLevel(settings['logLevel'])
deexec.runDecisionEngine(settings)


Debugging

To inspect the state of the decision engine elements (data & machine learning stores) after the various chains see the example below. NOTE: inspecting intermediate states requires the decision engine to be run with the option storeResultsEachChain (command line: "-w") on!


import logging

from demodels import DataStore
from demodels import logLevels
from demodels import MachineLearningStore
from demodels import ConfigObject

logger = logging.getLogger()
logger.setLevel(logging.DEBUG)

# --- example inspecting the data store after the preprocessing chain
ds = DataStore.importFromFile(os.environ['DECISIONENGINE']+'/results/BNPBatchProcessor/data/v0/dataFrom_Preprocessing.pickle')
ds.keys()
ds.Print()
ds['preprocessed_labels'].head()

# --- example inspecting the machine learning store after the training and booking chain
ml = MachineLearningStore.importFromFile(os.environ['DECISIONENGINE']+'/results/BNPBatchProcessor/data/v0/ml_lastChain')
ml.Print()
ml.preprocessingconf
ml.preprocessingconf[('v129','NumericalPreProcessor')]['MinMaxScaler'].data_max_

# --- example showing decision engine settings
co = ConfigObject.importFromFile(os.environ['DECISIONENGINE']+'/results/BNPBatchProcessor/config/v0/configFrom_Preprocessing.pickle')
co.Print()


Tutorial !PyCharm

!PyCharm is a very handy IDE for debugging Python source code. It can be up to run the Decision Engine stand-alone (i.e. like from the command line) and with API:


Stand-alone


    Download !PyCharm from here.
    Open project and point to the analyticsengine source code (to the directory where you did the git clone git@gitlab-nl.dna.kpmglab.com:decision-engine/analyticsengine.git)
    Configuration, in 'Preferences', check the following desired values:
        under 'Project: analyticsengine' / 'Project Interpreter':
            the correct Python version (currently 2.7.x of Anaconda)
        under 'Build, Execution & Deployment' / 'Console' / 'Python Console':
            the correct Python version (currently 2.7.x of Anaconda)
    Run/Debug Configuration:
        under 'Python' add new configuration
        script: DecisionEngine.py
        script parameters: -w ../macros/BNPBatchProcessor.py -c "set_training=True;set_mongo=True" (NB: double quotes!)
        working directory: /Users/gossie/fdr/analyticsengine/decision_engine/scripts
        python interpreter: check if it is the correct Python version (currently 2.7.x of Anaconda)
        environment variables: should contain those in analyticsengine/source.sh, for example:


PYTHONUNBUFFERED=1;
ANALYTICSENGINE=/Users/gossie/fdr/analyticsengine;
SIMULATIONENGINE=/Users/gossie/fdr/analyticsengine/simulation_engine;
DECISIONENGINE=/Users/gossie/fdr/analyticsengine/decision_engine;
PREDICTIONENGINE=/Users/gossie/fdr/analyticsengine/prediction_engine;
PYTHONPATH=/Users/gossie/fdr/analyticsengine/simulation_engine/python:/Users/gossie/fdr/analyticsengine/prediction_engine/batch_analysis/python:/Users/gossie/fdr/analyticsengine/mongodb/python:/Users/gossie/fdr/analyticsengine/decision_engine/python:/Users/gossie/fdr/analyticsengine/python:/usr/local/Cellar/root/5.34.34_1/lib/root;

You should now be able to press the 'play button' to run the decision engine with the specified parameters.

NB: you may have to bring !MongoDB in the correct state before executing the Decision Engine by running a script like:


#! /bin/bash
# --- setup environment (ROOT and Decision Engine) if needed
source ~/setup_root.sh; cd ../..; source setup.sh; cd -
# --- clear collections in MongoDB
python ../testscripts/mongoresetcollections.py
# --- define current analysis version in MongoDB
python ../testscripts/mongo_insert_currentanalysis.py --version 0 --analysis-name "BNPBatchProcessor" --macro "/Users/gossie/fdr/analyticsengine/decision_engine/macros/BNPBatchProcessor.py"
# --- import initial data into MongoDB
mongoimport --host localhost:27017 --db demoPEdb --username demoPEuser --password demoPEuser --collection incoming_labels --file /Users/gossie/fdr/bnp/train.json --jsonArray

This script can be executed in the Run/Debug Configurations window via "Before launch: Activate tool window" and adding the script:

    program /bin/bash
    parameters -c "source setup_mongo.sh" (NB: double quotes)


API

Follow the instructions above, and add a Run/Debug Configuration with:

    Python script serve.py (instead of DecisionEngine.py)
    parameters --settings prediction_server.settings.dev
    working directory: /Users/gossie/fdr/analyticsengine/prediction_engine/

For setting up the supporting services, see also: https://gitlab-nl.dna.kpmglab.com/decision-engine/analyticsengine/blob/master/docker/README.md#developing-the-decision-engine-with-docker


Unit tests

Set the same configuration as above for 'Stand-alone'. Do not forget to include the $DECISIONENGINE/tests directory in the PYTHONPATH as described in the !GitLab Testing section.


Tutorial unit/integration tests (TODO)

Description of how to write & use unit and integration tests.

