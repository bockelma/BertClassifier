# Tesar_Chennampalli_Bockelmann_8

Name:  Leonard Tesar  
Matriculation number: 4434355

Name: Bhanu Prakash Reddy Chennampalli  
Matriculation number: 6370655

Name: Niklas Bockelmann  
Matriculation number: 4121534



## Summary of the project

Develop a model for text classification by fine-tuning a foundation model
with a modest number of training examples. Then, test the trained model
on a custom dataset and compare the results with the original test set. 
To develop the model further, you will implement methods to provide a
confidence score and a way to reject samples from outside the given classes.

## Core Tasks

1. Use the 20 newsgroups dataset
(https://huggingface.co/datasets/SetFit/20_newsgroups) 
as training and testing data for your model.
2. Fine-tune a BERT foundation model with the
training data and evaluate the performance on
the test data. Document and justify design
decisions about the fine-tuning process (i.e.,
which specific foundation model, training
procedure, selection of training data, ...).
3. Collect additional data of ~100 samples from
modern forums (e.g., subreddits) corresponding
to the classes of the original data set. Evaluate
your model on this new data and compare the
results to the ones from the previous subtask 2.
Interpret your findings.


## Advanced Tasks

4. Research and implement a way to derive a
confidence score for your model that expresses
the certainty of the model in its decision.
5. Extend the model such that it can provide a
“null”/“other” class for any text that does not
belong to one of the 20 newsgroups (classes).
Your approach should allow a trade-off
between false positives and false negatives.
Evaluate your approach appropriately.

## Additional Task

6. We thought the approach interesting to modify the loss function, by
extending the rather standard cross-entropy loss with a distance metric.
The idea is inspired by the lecture on distance learning and has the goal
that a misclassification should result in a bigger loss if the
prediction and label do not share any common categories, and smaller if
they do. For that we assume that the label constists of categories,
separated by dots (e.g "rec.autos" and "rec.motorcycles" share a category,
while "rec.autos" and "sci.med" do not).

## AI Statement

AI was used in the following steps:
- idea finding for the distance loss function (intuition was tree-based,
ai suggested prefix based which was a slight improvement but finally jaccard-similarity which proved to best fit
our expected behavior)
- visualisation for evaluation (creating plots from the collected data)
- analyzing model training to save VRAM
- research known issues with the hugging face dataset
- webcrawler for reddit
- error message interpretation


## How to run the project / Explanation

There are two requirements.txt inside the `/requirements` folder, one
with cuda, one without. They should contain every library needed to run
the project.

The notebooks `basicBert.ipynb`, `distanceBert.ipynb` and `MLPBert.ipynb`
contain the training functions and some inspections on the dataset. These
do not have to be re-executed unless you want to re-run the training.
Specifically in `basicBert.ipynb`, you can also see the transfer learning to reddit,
the confidence calculation, the calibration error calculation and the OOD calculation.

`modles/*.pt` are the saved weights for each of our three, trained models,
while `*.csv` are our additionally collected (Reddit) datapoints. There is
one without null class and two with null class (once 20 per class, once 100
per class)

The evaluation of the models, including the plots for test and reddit data
are inside the `testAgainst[Null]RedditData.ipynb`, of which one version
works with the basic 20 classes and the other with the added "null" class.