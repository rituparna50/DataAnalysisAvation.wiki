
[ML_Aviation accidents ML findings.zip](https://github.com/rituparna50/DataAnalysisAvation/files/11434392/ML_Aviation.accidents.ML.findings.zip)
Welcome to the DataAnalysisAvation wiki!


Running Head: AVIATION ACCIDENT DATA ANALYSIS 1

**NTSB Aviation Accident Data Analysis using Machine Learning in Python**

**A Project Presented to**

**The Faculty of the Department of Industrial and Systems Engineering San José State University**

**In Partial Fulfillment of the Requirements**

**For the Degree Master of Science in Industrial and Systems Engineering**

**By**

**Rituparna Basu**

**May 2020**

AVIATION ACCIDENT DATA ANALYSIS

2

**SAN JOSÉ STATE UNIVERSITY**

**The Undersigned Project Committee Approves the Project Titled**  **NTSB Aviation Accident Data Analysis using Machine Learning in Python**

**By**

**Rituparna Basu**

**APPROVED FOR THE DEPARTMENT OF INDUSTRIAL & SYSTEMS ENGINEERING**

**\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Professor Niranjani Patel, Department of Industrial and Systems Engineering**

AVIATION ACCIDENT DATA ANALYSIS

3

**Table of Contents**

**Topic Page No.**

List of Figures 5 List of Tables 7 Abstract 8

1. Introduction 9 _1.1 Problem Statement 10_

2. Review of Literature 11 _2.1 Accident vs. Incident 11 2.2 Weather conditions 11 2.3 Cessna vs. Boeing 11 2.4 Supervised vs Unsupervised learning 13 2.5 Linear regression vs Logistic regression 13 2.6 K-nearest neighbors classification 14 2.7 Naïve Bayes Classification 15 2.8 Decision Trees Classification 15 2.9 Random Forest Classification 15_

3. Solution Methodology 16 3.1 Part I – Data Visualization 17 3.2 Part II – Data Analysis with machine learning algorithms 20

_3.2.1 Questions solved 20 3.2.2 Bias Variance Tradeoff 21 3.2.3 Data pre-processing 22 3.2.4 Label Encoding 22 3.2.5 Dataframe concatenation 23 3.2.6 Dependent and independent variables 23 3.2.7 Training and testing dataset 24_

AVIATION ACCIDENT DATA ANALYSIS

4

_3.2.8 Supervised learning algorithms 24 3.2.9 KNN Classification 25 3.2.10 Logistic Regression 25 3.2.11 Decision tree classifier 25 3.2.12 Random forest classifier 26 3.2.13 Naïve Bayes 26_

4. Analysis and Results 27 4.1 Part I – Data Visualization 27 4.2 Part II – Data Analysis with machine learning algorithms 38

_4.2.1 KNN classification 44 4.2.2 Logistic regression 46 4.2.3 Decision tree classification 47 4.2.4 Random forest classification 51 4.2.5 Correlation 55_

5. Conclusion 57 _5.1 Part I – Data Visualization 57 5.2 Part II – Data Analysis with machine learning algorithms 57 5.3 Predictive analysis_

6. Recommendations 59 7. References 60 8. Appendices 63-74

AVIATION ACCIDENT DATA ANALYSIS

5

**LIST OF FIGURES**

Figure 1 – FAA Logo 9 Figure 2 – NTSB Logo 9 Figure 3 – Cessna Plane 12 Figure 4 – Boeing plane 12 Figure 5 – Supervised and Unsupervised learning schematic 13 Figure 6 – Ideal linear regression curve 14 Figure 7 – Ideal logistic regression curve 14 Figure 8 – LabelEncoding for transforming categorical to numerical 22 Figure 9 – Basic idea of training and testing dataset 24 Figure 10 – Results of head() for dataset 28 Figure 11 - Results of head() for dataset contd. 28 Figure 12 - Results of head() for dataset contd. 28 Figure 13 – Total number of rows & columns in original dataset 29 Figure 14 – Datatype description of each field 29 Figure 15 – 30 Figure 16 – Information about variables/fields in whole dataset 30 Figure 17 – Output of checking for duplication of data 31 Figure 18 – Statistical values to get more information on dataset 31 Figure 19 – Different levels & quantities for field – engine type 32 Figure 20 - Different levels & quantities for field – country 32 Figure 21 – Graphical representation of countries with highest accidents 33 Figure 22 - Graphical representation of weather with highest accidents 34 Figure 23 - Graphical representation of flight-phase with highest accidents 35 Figure 24 - Graphical representation of aircraft make with highest accidents 36 Figure 25 - Graphical representation of aircrafts and how many engines 37 Figure 26 – Count values to denote different levels for each feature 38 Figure 27 – Showing added column "Injuries" 39 Figure 28 – Comparison showing columns dropped 40 Figure 29 – Division of categories and numerals 41 Figure 30 – Checking for null values 42 Figure 31 – Null values comparison before & after data preprocessing 43 Figure 32 – Dataset information after LabelEncoding and concatenation 43 Figure 33 – Output of training and testing datasets 44 Figure 34 – Depicting accuracy scores for each algorithm 44 Figure 35 – RMSE values for range K = 1 to 50. 45 Figure 36 – Validation error curve for range K = 1 to 50 46 Figure 37 – Prediction of injuries on testing dataset 46 Figure 38 – To find optimum value of K 46 Figure 39 – Logistic Regression output on training dataset 47

AVIATION ACCIDENT DATA ANALYSIS

6

Figure 40 – Prediction accuracy for logistic regression 47 Figure 41 – Confusion matrix for logistic regression 47 Figure 42 – Pairplot for decision tree classifier 48 Figure 43 – Close-up view of pairplot for decision tree classifier 49 Figure 44 – Decsion tree used for training model 49 Figure 45 – Confusion matric for decision tree 50 Figure 46 – Classification report for decision tree 51 Figure 47 – Random forest fitted on training dataset 52 Figure 48 – Confusion matric for random forest 52 Figure 49 – Classification report for random forest 53 Figure 50 – Exact count of each level of variable 54 Figure 51 – Correlation matrix of original dataset in form of heatmap 55 Figure 52 – Correlation matrix with numerals 56 Figure 53 – Time series chart showing number of events from 1982-2016 56

_Figures 54 – 93Table 1 - Prime questions solved for data visualization -- Appendices 61-71_

AVIATION ACCIDENT DATA ANALYSIS

7

**LIST OF TABLES**

**Table No. Page No.** Table 1 – Questions solved for data visualization

Table 2 – Questions solved for data analysis

Table 3 – Prediction accuracies for different machine learning algorithms

AVIATION ACCIDENT DATA ANALYSIS

8

**Abstract**

NTSB aviation accident database from 1982 to 2016 was used to perform a detailed data visualization and analysis project. This large dataset was cleaned, processed and wrangled to give a much better clean data without duplicate and missing values. Jupyter Notebook interface was used to perform this analysis by coding in Python. The goal was to find number of future injuries given the effect of all factors individually and their interactions with each other. Visualization was perfumed to get results that are unable to be found from a raw dataset. Graphs, plots, counts and statistical values were obtained through this method. After that machine learning algorithms were incorporated to train the model and then test it to predict more results. Prediction accuracies of such algorithms were also obtained. From the visualization part, it was found that US had the most events during this time frame with more accidents than incidents and most of them due to reciprocating, twin engine Cessna planes in visual metrological conditions and most of them during the landing phase of flight. From the data analysis part, it was interesting to find that decision tree classification had the highest prediction accuracy of 99.35 % and the least error obtained was 2.231 with KNN classification having 21 closest neighbors. This was a successful data analyses attempt as it provided a clean dataset to work with and gave insightful information about aviation accidents recorded during 1982-2016.

AVIATION ACCIDENT DATA ANALYSIS

9

**1. Introduction**

The National Transportation Safety Board, commonly referred to as the NTSB is a U.S government investigative agency which overlooks civil transportation accidents and incidents. This entails aviation accidents and incidents, highway crashes, marine accidents, railroad accidents etc. Their primary role is accident investigation and finding out major causes for such events. The purpose of this functional body is to not only find out primary causes of such mishaps but also create large number of datasets for future references. Established in 1967, the NTSB is involved whenever there is an accident or incident that requires sufficient evidence collection, preservation, investigation and reports (Reference 1). For aviation purposes, this agency conducts investigations for both civilian and military aircrafts. In certain cases, the NTSB may also ask the Federal Aviation Administration (FAA) for their assistance in collecting factual information at accident scenes. Reports made by the NTSB are based on such information. Often investigation reports published by the NTSB are helpful in announcing aviation laws, rules and regulations set by the FAA. In aviation industry the FAA and NTSB work close together to maintain safety and security.

![](RackMultipart20230509-1-65xfc_html_148398782cf5a6ae.png) ![](RackMultipart20230509-1-65xfc_html_5561ecb411f84954.png)_Figure 2- NTSB Logo. www.wikipedia.org/NTSB_

_Figure 1- FAA logo_

_https://www.faa.gov_

AVIATION ACCIDENT DATA ANALYSIS

10

**1.1 Problem Statement**

NTSB's aviation accident database has information about accidents and incidents from year 1962 and later within the borders of United States and international waters. Usually, a preliminary report is available on the internet after a few days of the accident or incident. Such new events are added to the already existing database and thus a current data set is maintained online on the NTSB's online page (Reference 2). After the investigation is complete, the preliminary report is replaced with a final report which contains fully explained information with their correct corresponding data.

An effort has been made here in this report to explore one such aviation accident dataset. This database has records of aviation accidents and incidents from 1982 to 2016. It is quite a large dataset as it has records not just in United States but also a few countries around it. The scope of this project is to visualize this dataset to come to conclusions and see some trends or

patterns. Ultimately, the goal will be to perform some machine learning algorithms on this dataset by dividing it up into training and testing dataset. These machine learning algorithms will then be utilized to do some predictive analysis.

AVIATION ACCIDENT DATA ANALYSIS

11

**2. Review of Literature**

According to NTSB's definition, a plane crash results in either an accident or an incident. **2.1 Accident vs. Incident**

Accident as described by the Convention on International Civil Aviation, refers to the "occurrence associated with the operation of an aircraft, which takes place from the time anyperson boards the aircraft with the _intention of flight_ until all such persons have disembarked, and in which a) a person is fatally or seriously injured, b) the aircraft sustains significant damage or structural failure, or c) the aircraft goes missing or becomes completely inaccessible". (Reference 3). Incident refers to as "an occurrence, other than an accident, associated with theoperation of an aircraft that affects or could affect the safety of operation" (Reference 4). **2.2 Weather conditions**

The field of weather condition has three levels of VMC (Visual meteorological conditions), IMC (Instrument meteorological conditions) and UNK(Unknown). In details, VMC conditions guarantee clear skies, calm winds, no possible storms or turbulence, essentially most favorable conditions for flying, where pilots can see outside their cockpit and can fly using visual references around. On the other hand, IMC means that pilots have to solely rely on instruments in order to carry out the flight operations. This is mainly due to the fact that weather is not VMC conditions and thus conditions are not favorable for visual refence flight. It could be due to strong winds, rainfall, fog etc. (Reference 5).

**2.3 Cessna vs. Boeing**

It is an understandable fact that even though aviation is an otherwise safe mode of transportation, smaller airplanes have less stability that larger ones (Reference 6). The fact that

AVIATION ACCIDENT DATA ANALYSIS

12

smaller airplanes have less number of engines make bigger airplanes with more engines more redundant and thus safer.

![](RackMultipart20230509-1-65xfc_html_8200dcf1237cde61.png)

_Figure 3- Cessna basic plane model. Reference 7_

Among the most common aircraft makes/types, there are the small twin-engine Cessna and big multi-engine Boeing, Airbus commercial airliners. Cessna, a leading small plane manufacturer "produces small, piston-powered aircraft as well as business jets" (Reference 7). Whereas, Boeing is the largest aerospace company and the leading manufacturer of aircrafts, jetliners, defense, space and security systems. Boeing products include commercial and military aircraft, satellites, weapons and defense systems. (Reference 8).

![](RackMultipart20230509-1-65xfc_html_c0eb7cbb39d8e140.png)

_Figure 4 - Boeing 737 Plane model. Reference 8_

AVIATION ACCIDENT DATA ANALYSIS

13

**2.4 Supervised & Unsupervised Learning**

The goal of supervised learning is to predict value of Y (dependent variable) with a maximum accuracy, given values of X (independent variables) are known. (Reference 9) � = �(�) + �

-where f denotes the relation between dependent and independent variables, x is the input or range of independent variables, Y is the output or dependent variable that algorithm is trying to predict, and C is the random error. Similarly, unsupervised learning entails not having to supervise/teaching the model, but it learns on its own. This method is important for exploratory analysis since it can identify patterns and structures in data by itself. (Reference 10) ![](RackMultipart20230509-1-65xfc_html_a143478c1ecb08c5.png)

_Figure 5 - Supervised and unsupervised. Reference 10_

**2.5 Linear regression & Logistic regression**

Linear Regression is used when a relationship needs to be established between one dependent variable (Y) and one or more independent variables (X).

� = ß! + ß"� + �

AVIATION ACCIDENT DATA ANALYSIS

14

where ß! is the y-intercept and ß" is the line slope, with C as error term. However, Logistic Regression is used when the response or dependent variable is categorical. The goal is to find relationship between features and probability of a specific outcome.

�(�) = ß! + ß"� + �

where _p(x) = p(y = 1 | x)_

Figures below show an ideal plot of linear and logistic regression respectively.

_Figure 6 - Linear regression curve_ ![](RackMultipart20230509-1-65xfc_html_bb6ca6baab61dbf9.png) **2.6 K-Nearest Neighbors classification**

![](RackMultipart20230509-1-65xfc_html_76d6d539c92618ba.png)_Figure 7- Logistic regression curve_

KNN, which can be used for both classification and regression problems, it uses the concept of "feature similarity" to forecast or predict the values of new data points. This indicates that the new point is given a value on the basis of how closely it resembles the values given in the training set (Reference 12). "Closest neighbors" is determined by mathematical distance metrics. The formula below shows how the computer algorithm finds distance in one of the most common ways (Reference 12).

![](RackMultipart20230509-1-65xfc_html_1dfee41cb88cd1a7.png)

AVIATION ACCIDENT DATA ANALYSIS

15

In this algorithm, K denotes the number of nearest neighbors. It is imperative to see that more the number of neighbors, more the comparison and so more accurate the prediction. So, a low K value indicates that model overfits on training data which gives high error rate on validation set. However, a high K value means that model performs undesirably on both training and test set. This leads to plotting a validation error curve which gives an optimal K value where this curve is at its lowest.

**2.7 Naïve Bayes Classification**

A classification technique which is based on Bayes theorem has an assumption that its predictors are independent from each other. It assumes that the presence of one feature does not affect the presence of other features in the dataset (Reference 13)

Figure 91 shows the equation used for Naïve Bayes, where P(c|x) is the posterior probability of target with given predictors, P(c) is prior probability of class, P(x) is prior probability of predictor and P(x|C) is likelihood which is probability of predictor given class. **2.8 Decision Tree Classification**

This algorithm builds classification/regression models in shape of tree, hence the name. The function is to break down a large dataset into smaller subsets, while building a decision tree. It forms a decision tree with decision nodes and leaf nodes. (Reference 14). Figure 92 shows how a decision tree is constructed.

**2.9 Random Forest Classification**

This is a set of decision trees from a randomly selected subset of training dataset. It is called as an ensemble tree-based learning algorithm. It combines the votes from all these decision trees to decide the final class of testing object. (Reference 15). Figure 93 shows how this algorithm performs.

AVIATION ACCIDENT DATA ANALYSIS

16

**3. Solution Methodology**

This project has been divided up into two parts. In **part I, basic data visualization** has been performed. In order to do that, some preliminary mandatory steps have been done which include data cleaning and processing. In **Part II, data analysis** has been done. Also, machine learning algorithms were performed in part II as well.

The steps taken for this data analysis project were meticulously chosen and proceeded one after another to ensure proper data collection, sorting, cleaning and analysis. First of all, the project purpose was understood and some literature reviewed. Since the project entailed aviation reports, literature was reviewed on that aspect which included websites and articles from NTSB and FAA accident reports. More information was acquired to understand difference between accident and incident, what type of planes were more involved in accidents etc.

Second step was to get the data. The dataset obtained from NTSB's Aviation Accident dataset has information pertaining to plane crashes resulting in accidents and incidents. From 1982 to 2016. Some of the data involved are regarding type of investigation if that meant accident or incident, the date of the event, the location and country of the event, injury severity in terms of fatal or non-fatal, aircraft damage in terms of substantial or destroyed. It also has information regarding the category of aircraft which pertains to if it is an airplane, glider, helicopter, non-powered, parachute etc. Also, make and model and engine type of aircrafts re mentioned in the database as well for more scrutinized analysis. Also, purpose of flight was important to figure out if the flight was for personal, commercial, firefighting, airshow, air rescue etc. Further another crucial piece of information provided in the database are numbers relating to number of fatalities, number of serious injuries, number of minor injuries in each event (accident

AVIATION ACCIDENT DATA ANALYSIS

17

or incident). With all these gathered information, multiple questions have been asked to do further analysis.

Then, the dataset obtained was explored and cleaned. This is called "Data Wrangling". "Examination of the input dataset" was performed to perform basic visualization of input dataset. 4. A lot of data values were empty or duplicated. Such fields were fixed and have been explained below. After that, dataset was enriched. After a clean data was obtained, it was manipulated to get most value out of it. Date components in the dataset were handled, unnecessary columns were dropped, and one essential column was calculated and added. When this step of collecting, preparing and manipulating data was performed, caution was taken to not include and unintended bias or other unnecessary patterns into dataset. Because of this when the model was trained on unbiased data, it ensures that it won't interpret any recurring bias. Thus, an essential step of this project was to ensure that dataset isn't regenerating any bias that could lead to unfair or bias outputs which in turn would hamper our predictions, analyses and outputs. Then, visualizations were obtained on dataset. Multiple graphs and plots were generated that gave a better picture of present data.

**3.1 Data Visualization**

Part I, data visualization helped understand the dataset in more depth. Some questions that have been tried to be answered through this part I include –

• _Which type of accident to occur the most?_

• _What type of aircraft has the most accidents?_

• _Which weather condition contributed to majority accidents?_

• _Which country had the most record of accidents?_

• _What type of damage incurred was the most?_

AVIATION ACCIDENT DATA ANALYSIS

18

• _Which phase of flight caused majority accidents?_

• _How has the trend of accidents evolved over the years?_

Jupyter notebook platform was used to write the code using python 3 coding language. From the data obtained that portrays data from 1982 to 2016, basic python code was written to perform basic statistical analyses on information. Some of the questions dealt with are which type of accident happened the most often, which aircraft type has the majority accidents, where in the world do most accidents occur, which season is responsible for majority accidents, how have accidents evolved in the US and which countries are most responsible for accidents.

To start off, some of the basic packages were loaded like NumPy, pandas, matplotlib and seaborn. The dataset "AviationDataEnd2016UP" was imported as a comma separated file in Jupyter notebook, as in Figure 54. This dataset has been obtained from NTSB's website. This dataset was imported and stored into a data frame called "mydata". Figure 55 shows the code snippet to get information on number of rows and columns in this dataset. Figure 36 shows the code snippet of finding out what datatypes each field/column in the dataset pertain to. Among these columns/fields, "Event.Date" is an object type and was changed into datetime format for later computations as shown in Figure 57. Figure 58 is for finding some more information about the dataset which tells which fields are fully filled and which are not. This is important as technically all fields should have data in all 79293 rows for good data analysis. Similarly, in figure 59, the dataset has been checked for duplication of data. Just like empty/missing data messes up data analysis, similarly, duplication of data has a similar effect too.

Now it is also important to get some idea about statistical values for the whole dataset. That has been performed in figure 60. Figure 61 shows a detailed step to find more information on each field. It is done to see how many different kinds of levels each field has and as well as

AVIATION ACCIDENT DATA ANALYSIS

19

how many. Similarly figure 62 shows which country has the highest number of accidents during the given period. Also, it has been computed to see which weather condition contributed to the most number of accidents and also which phase of flight had the most accidents.

On getting an overall information about the data frame, it shows that the dataset contains a track of 84262 events (including accidents and incidents) and a total of 31 columns. It is clear that there aren't any null objects as each data column contains a value to make it an informative dataset. However, not all columns are useful for our analyses. Those particular columns have been disregarded for example accident number, latitude, longitude, airport code, airport name, air carrier, weather condition, report status.

In all these fields, there have been missing data as shown in figure 58. Such empty fields have been replaced with NA as applicable as shown in Figure 63. Fields that have string data are the ones dealt with in this code fragment where empty cells have been filled out by string literal "NA" or not applicable. This has been done so that no cell in any field remains null or void, which could hamper future data analysis.

From the data obtained that portrays data from 1982 to 2016, basic python code was written to perform basic statistical analyses on information. Some of the questions dealt with are which type of accident happened the most often, which aircraft type has the majority accidents, where in the world do most accidents occur, which season is responsible for majority accidents, how have accidents evolved in the US and which countries are most responsible for accidents.

After loading the basic packages, the dataset "Aviation Accident" was imported as a comma separated file in Jupyter notebook. This dataset was imported and stored into a data frame. On getting an overall information about the data frame, it shows that the dataset contains a track of 84262 events (including accidents and incidents) and a total of 31 columns. It is clear

AVIATION ACCIDENT DATA ANALYSIS

20

that this is a very informative dataset as each data column contains a wide range of values. However, not all columns are useful for our analyses. Those particular columns will be disregarded for example accident number, latitude, longitude, airport code, airport name, air carrier, weather condition, report status.

A further count study was performed to see how many levels were there for each variable. This gives a better sense of total how many features were being dealt with inside per variable. Also, a separate "category" field was created to see the detailed levels of some important variables like, "Investigation type", "aircraft damage, "Number of engines" etc. A category count function was performed to see the exact number of levels each feature/variable had.

**3.2 Data Analysis (Machine Learning)**

Part II was primarily data analysis using machine learning algorithms. Considering the difference between supervised learning and unsupervised learning, it was decided to apply supervised learning algorithms to this dataset to perform its analysis. It is considered that this dataset having a large amount of values (79293 rows) could perform well once the algorithm was applied to train the model and then that learning could be applied to a small part of data. This is considered to be better way of predictive analysis in this case rather than unsupervised learning where the model has to learn on its own. So, part II of this project has only been done using supervised learning techniques – linear and logistic regression, KNN classification algorithm, naïve Bayes classifier, decision trees and random forest classification.

**3.2.1 Questions solved –**

Some of the questions answered in Part II were –

• Which variables more important than the rest?

AVIATION ACCIDENT DATA ANALYSIS

21

• What's the size of training and test dataset?

• What were the prediction accuracies of different algorithms?

• What was the error?

• Can predictions accuracies be improved?

Machine Learning algorithms helped get a better insight into predicting future patterns. Now, when it comes to main data analysis and predictive analysis, there are two main functions – supervised and unsupervised learning. In case of supervised learning, some idea of output values for given sample are known. It is as if we know what we are looking for. So, in this case, given a set of input and desired output data, a function is introduced that best approximates the relationship between the given input and desired output (Reference 10). Supervised learning works with guidance but unsupervised learning does not require guidance. Machine can learn on its own (Reference 11) . It is to be noted that correct output is obtained from training data. Also, noisy data will definitely reduce effectiveness of the model. In case of supervised learning, two things need to be considered and they are model complexity and bias-variance tradeoff. These two are interrelated.

**3.2.2 Bias Variance Tradeoff**

This concept also leads to model generalization. In any model there is a balance between bias (constant error term) and variance (amount by which error may vary across different models). Bias and variance always act opposite to each other. If bias for a model were to be high, variance is low and vice-versa. Usually, the goal of a data analysis scope should be to have a somewhat higher bias and lower variance. (Reference 9)

AVIATION ACCIDENT DATA ANALYSIS

22

**3.2.3 Data Preprocessing**

In order to clean some data, it is required to get rid of some columns that are not essential for the analysis. Figure 65 shows columns that are being dropped. Some columns have multiple cells that have missing values. Missing values have been taken care of by mean() function. Fields of "Number of engines", "Total fatal injuries", "total serious injuries", "Total Minor injuries" and "Injuries" and "Total Uninjured" have been cleaned and processed this way. There were a lot of null cells in these fields that needed to be filled up in order to do analysis properly. A correct analysis cannot be done with missing data fields.

**3.2.4 Label Encoding of dataset**

Once all the data has been cleaned, it's time to divide up the dataset into categorical and numerical fields. Figure 43 shows the creation of two data frames. They are categories and numbers. This is done to get a better idea of how many fields are categorical and numerical. Once data has been wrangled and preprocessed, now it's the stage for predictive data analysis. The first step is to perform label encoding. Label encoding in python is done by using Sklearn Library. This tool is used for encoding levels of categorical variables into numeric values (Reference 15). The purpose of Label Encoder is to encode labels with any value between 0 andone less than the total number of classes. In case of a repeated label, the same value is assigned asbefore.

![](RackMultipart20230509-1-65xfc_html_a71af2ae1642e22d.png) ![](RackMultipart20230509-1-65xfc_html_688b84ba933c47fb.png)_Figure 8 - Function of label encoding to transform categorical into numerical variables_

AVIATION ACCIDENT DATA ANALYSIS

23

Figure 8 above depicts an example how categorical variable country has been label encoded into numerical values. Figure 68 shows how Label Encoding Function has been performed on the dataset to transform all the categorical variables like "Weather Condition", "Aircraft Make" etc. into numerical assigned values.

**3.2.5 Dataframe Concatenation**

Once data preprocessing and Label Encoding has been performed, these two data frames will be combined again. Using the concatenation concat() function, shown in Figure 69, the numerical variables and categorical variables that were just label encoded into respective numerical variables were combined together to make it a whole numerical dataset. This new concatenated dataset can now be used to perform a proper data analysis. Analysis of data requires a homogenous dataset where all are of one same type. Now, our dataset is ready to undergo some predictive analysis.

**3.2.6 Dependent & independent variables**

Once figure 30 has been obtained which shows the new modified and improved dataset is ready for training and testing, it is essential to determine which is independent and dependent data. From the scope of this project, it can be seen that the goal is to primarily predict the number of injuries and injury severity on the basis of other contributing factors like number of engines in the plane, type of plane, weather condition etc. Therefore, dependent variables have been chosen as the fields of "number of injuries" and "Injury severity" and independent variables are all the remaining fields in the dataset. Considering basic plots, dependent variables are mostly presented on the Y or longitudinal axis and independent variables on the X or horizontal axis. Therefore, figure 70 shows how this above function has been performed to separate the dependent and independent variables in the dataset (Reference 20).

AVIATION ACCIDENT DATA ANALYSIS

24

![](RackMultipart20230509-1-65xfc_html_e96f0e1bab327b4.png)_Figure 9 - Basic idea of training and testing dataset. Reference 12._

**3.2.7 Training and Testing dataset**

According to figure 9 above, it is known that most part of cleaned dataset should be used for training the computer model. The remaining part of the dataset that wasn't used for training will be used for testing. This makes sure that the computer model is using major part of the dataset to learn and will use the smaller part of the dataset to perform its predictive analysis. Figure 71 shows how training and testing has been performed to our dataset (Reference 12).

Now, it's time to apply supervised learning techniques. The techniques chosen to be performed on this dataset are Logistic regression, K-Neighbors classification, Gaussian Naïve Bayes, Decision Tree and Random Forest. The theory behind all these techniques have been described earlier.

**3.2.8 Supervised learning techniques**

This Figure 72 shows how all the supervised learning techniques have imported. All these machine learning techniques and algorithms are pre-saved in a package called sklearn which is also referred to as scikit-learn. These algorithms will be applied to the processed aviation dataset and accuracy scores obtained will be compared. In order to for these packages to be called in the code and implement their method into the dataset, it has been chosen to initialize these packages

AVIATION ACCIDENT DATA ANALYSIS

25

as some variables as declared in Figure 73. Once all the above algorithms have been initialized with their respective variable names, it's time to train the model on predetermined training dataset. Figure 74 shows how that has been performed. Once these algorithms have been applied on the training dataset, it is time for the algorithm to apply on test dataset to predict accuracy scores. Figure 75 depicts how the code was written to apply algorithm to testing dataset. **3.2.9 KNN – Supervised Learning Algorithm**

K nearest neighbors' analysis was performed on the dataset. As explained earlier, KNN, which can be used for both classification and regression problems, it uses the concept of "feature similarity" to forecast or predict the values of new data points. This indicates that the new point is given a value on the basis of how closely it resembles the values given in the training set. To perform KNN, scaling was performed where distance metric was taken into consideration. Figure 77 shows how scaling was performed on already determined training and testing dataset. Also, Figure 78 shows the code written to find the error values with respect to increasing K (number of neighbors) values around. Finally Figure 79 shows how a validation error curve has been plotted to find the K value that gives the optimum number of neighbors required in KNN clustering algorithm. Figure 80 shows prediction on the test dataset. Also, in order to know the optimum number of K or number of nearest, a code was written as shown in Figure 81. **3.2.10 Logistic Regression – Supervised learning algorithm**

Logistic regression has also been performed on the training dataset. Figure 82 shows how this training of the model was performed to achieve a prediction accuracy. **3.2.11 Decision Trees**

Decision Trees are considered to be non-parametric form of supervised learning implemented for both classification and regression. The objective is to make a model which

AVIATION ACCIDENT DATA ANALYSIS

26

predicts value of target variable while learning decision rules obtained from existing data. A pairplot has been plotted for decision tree as in Figure shows more computation done for decision tree (Reference 14). A new package called train\_test\_split and DecisionTreeClassifier were imported. Once the decision tree classifier was used to train the model, it is also used to predict on the test dataset as in figure 86.

**3.2.12 Random Forest**

Decision tree algorithm is often compared to random forest classification. According to Figure 87, the library of RandomForestClassifier has been imported and fitted on the training data. Further, a prediction has been obtained on the testing dataset, as shown in Figure 65. Also, just like decision tree, a confusion matrix and classification report has been produced by this algorithm, like in Figure 66. These two confusion matrix and classification report obtained for both decision tree and random forest are compared to see which one is more accurate. **3.2.13 Naïve Bayes**

Naïve Bayes is another form of supervised learning algorithm performed on the dataset. This algorithm is based on Bayes' theorem, an equation defining the relationship of conditional probabilities of statistical quantities. An assumption is made in this algorithm that states that data from each field is drawn from a Gaussian distribution. In the end, a correlation matrix and heat map were plotted as in figure 89 and 90. This was done to see which variables affected which other variables and by how much. Correlation is an important concept to understand how the output gets manipulated by not just one input but also the interaction of different inputs with each other (Reference 18). Finally, a time series chart was also plotted to see the pattern of aviation accidents/events from 1982 to 2016. This visual trend is useful to predict future possibilities.

AVIATION ACCIDENT DATA ANALYSIS

27

**4. Analysis and Results**

**4.1 Data Visualization**

![](RackMultipart20230509-1-65xfc_html_54c99c751d1ecc7a.png)_Figure 10- 5 samples of dataset- mydata.head() results._

![](RackMultipart20230509-1-65xfc_html_104b47a1b5f7ea5f.png)_Figure 11- Contd. mydata.head() results._

![](RackMultipart20230509-1-65xfc_html_b2187aa9aef01275.png)

_Figure 12 – Contd. mydata.head() results_

Figure 10 shows the solution to figure 20 in appendix. On importing the dataset, it is pertinent to have a look at what the dataset looks like, how many columns and rows there are. Some of the basic information regarding this dataset that we get are that it has 31 columns and

AVIATION ACCIDENT DATA ANALYSIS

28

since the command given was mydata.head(), it shows an example of the first five rows in the output. All the 31 columns are named as can be seen on the top e.g. Event id, investigation type, accident number, number of injuries etc. Figure 10, 11 and 12 are a continued snapshot. If looked at them together, there are 31 columns, including the columns after "Airport.Name" in Figure 11. Now as per Figure 13, there are a total of 79293 rows and 31 columns.

![](RackMultipart20230509-1-65xfc_html_110059afac58d48.png)_Figure 13- Total number of rows and columns in original dataset._

As per figure 14, a clear picture shows what datatype each field/column pertain to. There are 7 fields that are of float nature and 24 fields are of object type.

![](RackMultipart20230509-1-65xfc_html_a6307b3230307c20.png)

_Figure 14 – Datatype description of each field._

AVIATION ACCIDENT DATA ANALYSIS

29

![](RackMultipart20230509-1-65xfc_html_6aeacd07975714a.png)_Figure 15 --- Event.Date changed from object to DateTime_

![](RackMultipart20230509-1-65xfc_html_cbf97e6745403d3.png)_Figure 16 – Information about variables/ fields in whole dataset._

Figure 16 is the output of figure 35. It shows which fields have all 79293 values filled out and how some fields don't have all filled out. For example, field of location has data for all 79293 fields whereas field of country has 78786 sectors filled out. Similarly, aircraft category

AVIATION ACCIDENT DATA ANALYSIS

30

has 22477 cells filled out only and thus the remaining are missing. This shows that there are some missing data for certain fields. This part of the code is useful as it helps understand which fields have all cells filled out and which don't. This understanding is important as data analysis cannot be performed with empty fields as that affects proper analysis. In such scenarios, such empty fields are filled up/replaced with some user defined values.

![](RackMultipart20230509-1-65xfc_html_c645c993f70c8706.png)

_Figure 17 - Output for checking duplication of data_

Figure 17 shows that it is important to check for duplicate in the dataset. It can be seen in this result that all 79293 rows have data filled in with unique values and thus there are no duplication. Since this is a Boolean test, it is checking for duplication and the output "false" for these rows guarantee that there is no duplicate or repeated data in these fields. ![](RackMultipart20230509-1-65xfc_html_66db1e71be498a6c.png)_Figure 18 – Statistical values to give more information on dataset._

AVIATION ACCIDENT DATA ANALYSIS

31

Also, getting a little more in details in Figure 18, to see numeric data, comparing between number of total fatal injuries, serious injuries, minor injuries and uninjured, it can be seen that there's more total uninjured than the rest. It is interesting to note the mean value of all injury fields combined is less than mean value of total uninjured. Also, majority events have resulted in either uninjured cases with total of 69673 or total fatal injuries of 57059. Also, looking at the standard deviation, it can be seen that the total uninjured has a large standard deviation compared to the other values, which proves the above observations as well.

_Figure 19 – Different levels and quantity of each level for field - engine type._ ![](RackMultipart20230509-1-65xfc_html_ac2140043d110eb9.png)
#
_Figure 20 - Different levels and quantity of each level for field - country_ ![](RackMultipart20230509-1-65xfc_html_6cca2547b368f8f5.png)

AVIATION ACCIDENT DATA ANALYSIS

32

Figures 19, 20 and 21 show the different levels and their quantities for each field in the dataset. From figure 19, it shows that there are 14 levels with the quantity of reciprocating being the highest. Similarly, in figure 20, the number of recorded accidents is highest in United States with a high number of 74734 compared to other countries. This answers our question, that among other countries, United States has the most accidents as recorded by the NTSB between 1982-2016. Also, it can be seen that there have been more accidents than incidents during the time frame of 1982-2016. A graphical representation has been shown to visually display the countries with number of accidents. Similar depiction has been presented by figure 21 which tells that during the given years, US had the highest number of recorded mishaps.

![](RackMultipart20230509-1-65xfc_html_cc54f2a5fa2df59f.png)_Figure 21 -Graphical representation of countries with highest accidents_

It is crucial to know which weather condition caused the major accidents during this time period. The field of weather condition has three levels of VMC (Visual meteorological conditions), IMC (Instrument meteorological conditions) and UNK(Unknown). The NA sections

AVIATION ACCIDENT DATA ANALYSIS

33

identify the missed data which has been separately done. Figure 22 shows that VMC has the most accidents. This is surprising because one expects that most accidents would occur when they are IMC, with low visibility. However, more accidents have occurred during perfect weather conditions, which could perhaps lead to factors like overconfidence of pilots or better safety with instruments in low visibility.

![](RackMultipart20230509-1-65xfc_html_189de18a6e16e6e1.png)

_Figure 22 – To see which weather condition had the most mishaps._

Figure 23 shows that the maximum number of accidents occurred during the landing phase of flight with a high number of 19209. It could be concluded that landing is the most dangerous phase of flight compared to other phases like take-off, climbing, descent, maneuvering or taxying etc. It can be understood that during landing there are added risks to the pilot's workload. Not only does he have to bring the plane down safely to the ground, but also make sure he maintains clear communications with the tower at all times as well as ensure there are no obstacles on the assigned landing runways. There have been some unfortunate landing

AVIATION ACCIDENT DATA ANALYSIS

34

mishaps caused in the past due to standing aircrafts on the runways that the tower did not see or make note of. Such mistakes happen and thus landing is a crucial step, where any misstep could be fatal.

![](RackMultipart20230509-1-65xfc_html_78e8532ba92a1dc7.png)

_Figure 23 – To see which phase of flight had the most mishaps._

AVIATION ACCIDENT DATA ANALYSIS

35

![](RackMultipart20230509-1-65xfc_html_d87684c9e06f10ad.png)

_Figure 24 – To see which make of aircraft had the most accidents_

Figure 24 shows how little planes are more prone to accidents than much larger ones. Cessna has the highest number of recorded accidents during the given time period with 17105

mishaps. It is important to note that Cessna, Piper and Beech are manufacturers of comparatively smaller aircrafts mainly for 2, 4 or less than 10 passengers. Most of the time these aircrafts are used for personal, leisure and business needs. These companies do not manufacture large aircrafts for carrying some 100+ passengers. Interestingly these manufacturers are the ones that have the most recorded accidents. It could be due to the fact that smaller planes have an inherent

AVIATION ACCIDENT DATA ANALYSIS

36

lesser stability than larger planes. Thus, Boeing and Grumman which primarily make large cargo or passenger commercial airliners have less than 2000 recorded accidents in the time period. ![](RackMultipart20230509-1-65xfc_html_b80336682753eb8b.png)

_Figure 25 – To see aircrafts with how many engines had the majority accidents_

Interestingly enough, figure 25 also proves our hypothesis that smaller planes have lesser stability and thus are more prone to accidents. It can be seen that most accidents occurred with single engine aircrafts than multi-engine ones. With reference to figure 24, Cessna and Piper mostly have single engine small aircrafts and thus are more propane to accidents when there is an engine-failure event. However, bigger make aircrafts like Boeing's Airliners are less risky as they have multi-engine planes. In the unlikely event of an engine failure or engine fire in one engine, these big planes have the capability of still flying to a safe landing zone with the remaining engines. Thus, it lets them buy more time with existing and remaining working engines.

Considering all this, it can be concluded as of now saying that during the time period of 1982-2016, majority aircraft events recorded by the NTSB were accidents instead of incidents. Among those, majority happened in the US during visual and favorable weather conditions and landing phase of flight. Also, small aircrafts with single engines are more prone to failure than large aircrafts like those manufactured by Boeing with multi-engine planes.

AVIATION ACCIDENT DATA ANALYSIS

37

![](RackMultipart20230509-1-65xfc_html_128cdabc63379478.png)

_Figure 26 - Count values to denote different number of levels for each feature_

It can be seen that each variable has more than one level and it correspondingly shows the datatype as well. Although most variables are object type, there are some that are float types as well. Variables like "Investigation Type", "Amateur built", "Weather Condition", " Aircraft Damage", "Number of engines" etc. have 2, 2, 3, 3, 6 levels respectively. Now, towards the bottom of the list there are some variables like "Airport Code", "Model", "Location" that have a

AVIATION ACCIDENT DATA ANALYSIS

38

large number of levels. This can be clearly seen when the database is opened up in excel and using the "filter" option, these levels can be specifically known.

Figure 26 shows that variable "Investigation types" has two levels for data holding and they are accident and incident. "Aircraft damage" has three levels and they are substantial, destroyed and minor. "These detailed descriptions of each level per feature is important due to the analyses aspect of it. This can be used to separate certain levels and analyze just on that level. **4.2 Data Analysis with machine learning algorithms**

Figure 64 has been done to add an extra column called "Injuries". There are other columns that show minor injuries, serious injuries and uninjured. However, any kind of injury has been combined altogether and referred to as "Injuries" and then we have "total uninjured". It can be seen on figure 27, to the extreme right. New column "Injuries" has been added. ![](RackMultipart20230509-1-65xfc_html_b2120d5e2a729912.png)_Figure 27- Showing added column "Injuries"._

In order to clean some data, it is required to get rid of some columns that are not essential for the analysis. Figure 65 shows columns that are being dropped. Columns that were dropped from the dataset include – Accident Number, Latitude, Longitude, Registration Number, Airport Code, Airport Name, FAR. Description, Amateur Built, Engine Type and Publication Date. These fields were not essential in analysis. For example, airport code is not going to give us any vital information. There are going to be innumerable values for that. The only columns that are being

AVIATION ACCIDENT DATA ANALYSIS

39

kept are either categorical ones with a few levels or numerical ones that give valuable information like number of injuries, number of engines etc. Figure 28 shows the upper table having all columns without any being dropped. The lower table in the same figure shows columns after being dropped. For example, right next to "Investogation.Type", column named, "Accident Number" has been dropped. Similarly, next to "Country", columns of "Latitude", "Longitude" & "Airport Code" have been dropped too. So, it can be seen that in the bottom output table, right next to "country", there appears now "Injury Severity", "Aircraft Damage", "Aircraft Category" etc.

![](RackMultipart20230509-1-65xfc_html_72f9681da40b6f5e.png)_Figure 28 – Comparison showing columns dropped_

AVIATION ACCIDENT DATA ANALYSIS

40

Figure 66 is useful to see how fields that have missing data have been taken care of. Since, missing data has the ability to tamper with accurate analyses, cells that have missing data have been filled out with the mean value of that whole column/field. For example, in the "number of engines" column, a mean value has been calculated for all existing values in the column/field. That mean value has replaced the missing cells. This makes sure that all 79293 rows of every column have been filled.

Result of figure 66 has been portrayed in figure 29. When two data frames (categorical and numerical) have been made, head() was used to see if the 2 data frames have the correct fields in them. The upper output table shows the categorical fields only and lower output table shows numerical fields only.

![](RackMultipart20230509-1-65xfc_html_b499c7cda7a3ab33.png)_Figure 29 – Division of categories and numerical_

AVIATION ACCIDENT DATA ANALYSIS

41

After all this data wrangling has been done e.g. filling up missing data with mean values, dropping non-essential fields from the dataset, it is important to make sure if preprocessing has been done accurately. This is done by checking if there are any null sections. Figure 30 shows null() function run on both categorical and numerical data frames. The output shows "0" for all fields which indicates that there are no null/empty cells. Hence, all fields have been filled with values.

![](RackMultipart20230509-1-65xfc_html_d4ec756c609f5015.png)

_Figure 30 – Checking for null values_

Figure 31 depicts a before and after picture of variables in the dataset. Yellow areas indicate null fields and purple areas indicate sections filled with data. The image on the left shows how there are a lot of null sections whereas after data processing has been done, there are no null sections as shown on the image on the right.

AVIATION ACCIDENT DATA ANALYSIS

42

![](RackMultipart20230509-1-65xfc_html_7472a28e29da5d7f.png) ![](RackMultipart20230509-1-65xfc_html_1407102feee6a659.png)_Figure 31 - Null values comparison before and after data preprocessing_

![](RackMultipart20230509-1-65xfc_html_1e162b19e3c7d4c0.png)

_Figure 32 – Dataset information after Label Encoding and concatenation_ It can be seen that figure 32 is the output of figure 68 and 69. Previously, some variables here were categorical and some were numerical like in figure 16. On comparing between Figure 16 and figure 30, it can be clearly seen that Figure 16 was a preliminary form of output with no data cleaning or processing. However, data was cleaned and processed from after Figure 16. Un essential columns were dropped, a new column was added, missing data was replaced, duplicate data was handled with, two data frames (categorical and numerical variables) were created,

AVIATION ACCIDENT DATA ANALYSIS

43

categorical variable was changed into numerical data and finally all combined again to form another refined dataset. Therefore, Figure 32 is the result of all the above steps and shows how all variables/fields that make up this new modified dataset has integer values, referred to as "int64", hence indicating numerical values. Also, it is worth noticing how all variables/fields have "79293 non-null" values which indicate that there is no empty cell. This is a very satisfactory dataset that can be used to move into the next step of training and testing the dataset to perform predictive analysis.

Dataset has been divided into two datasets-training and testing like figure 71. The first 80% of the dataset was used for training the computer algorithm what it is desired to learn in order to predict. Remaining 20% of dataset is used by the computer algorithm to apply what is has learned from being trained. The output is shown in figure 33. Out of 79293 rows of values, 80% of that amounts to 63434 values which is depicted as the length/size of training dataset and the 20% of original size amounts to 15859 which has been used for testing the algorithm.

![](RackMultipart20230509-1-65xfc_html_7e6399b824fb2fe6.png)

_Figure 33 – Output of training and testing dataset._

The algorithm successfully trains our dataset as per the algorithm's theoretical purpose and then that is applied on the minor part of test dataset to predict accuracy scores of each. Figure 34 shows the accuracy scores of each algorithm.

![](RackMultipart20230509-1-65xfc_html_defd4e5a6dbe228c.png)_Figure 34 – Depicting accuracy scores of each algorithm._

AVIATION ACCIDENT DATA ANALYSIS

44

It can be seen that the algorithm of "Random Forests" gives the highest prediction score of 97.6%, whereas algorithms like logistic regression gives a low accuracy score of 44.77%. It can be hypothesized that due to the large quantity of the dataset, random forests get a better sampling availability to perform their algorithm and hence provide a better accuracy. **4.2.1 KNN classification results**

Once scaling has been performed, it can be seen that errors are decreasing with increasing K up to a certain point and then number of errors increase again. Figure 35 shows the output of the above. RMSE, which is root mean square error is the standard deviation of errors. ![](RackMultipart20230509-1-65xfc_html_be88fcfbaa82d9aa.png) ![](RackMultipart20230509-1-65xfc_html_a345d75f98531f2.png)_Figure 35– RMSE values for range of k values from 1 to 50._

AVIATION ACCIDENT DATA ANALYSIS

45

![](RackMultipart20230509-1-65xfc_html_6a41efd43eb9cad4.png)

_Figure 36– Validation error curve for K = 1 to 50._

The validation error curve has been plotted to find the optimum value of K which gives the least error. From figure 35, it can be seen that K = 22 is that optimal K value. After this a prediction function has been applied on the test dataset which gives the output as below Figure 35.

![](RackMultipart20230509-1-65xfc_html_cadf383677fcc7be.png)_Figure 37 – Prediction of injuries on testing dataset_

This prediction shows the number of injuries on the test dataset. It has also been found that K, number of nearest neighbors produced by the algorithm is 25, whereas RMSE is least for K=22. This disparity can be due to running it multiple times and the algorithm giving different output values at different times.

AVIATION ACCIDENT DATA ANALYSIS

46

![](RackMultipart20230509-1-65xfc_html_c0ce03007addb527.png)_Figure 38 – Optimum value of K = 25._

**4.2.2 Logistic Regression**

In order to predict on test dataset, it is essential to train the dataset on this algorithm as well. The output obtained on training the dataset is shows in figure 39.

![](RackMultipart20230509-1-65xfc_html_6050d4e23398b84d.png)_Figure 39 – Logistic Regression Output for training dataset._

A prediction was made on the test dataset after the model was trained using logistic regression algorithm. The accuracy obtained by this method is 0.76, which is a good accuracy. ![](RackMultipart20230509-1-65xfc_html_aaaa8a97b0c03c98.png)_Figure 40 – Prediction accuracy of Logistic regression_

Also, a confusion matrix was plotted to see the number of false positives, false negatives, true positives and true negatives as in Figure 41. This matrix shows the true positive to be , and false negatives, the ones that they are missing are --

AVIATION ACCIDENT DATA ANALYSIS

47

![](RackMultipart20230509-1-65xfc_html_a0bbb1a1bde14e01.png)

_Figure 41 – Confusion matrix of logistic regression._

**4.2.3 Decision Trees**

Moving onto decision trees, a pair-plot has been plotted to see the correlation between independent variables. Figure 42 shows the overall pairplot for finding correlation between variables. Figure 43 shows a close-up view of the top line. Although Figure 42 is not very detailed to see, it can still be seen that pairs of independent variables with a higher correlation gives a ,more linear scatter plot than the independent variables that have a relatively lesser correlation.

AVIATION ACCIDENT DATA ANALYSIS

48

![](RackMultipart20230509-1-65xfc_html_e88aefd84e587f43.png)_Figure 42 – Pairplot of decision tree for independent variables._

AVIATION ACCIDENT DATA ANALYSIS

49

![](RackMultipart20230509-1-65xfc_html_4814383a071d7229.png)_Figure 43– Close up view of pairplot for decision tree._

When decision tree is being fitted on the training model it gives an output as follows in Figure 44. It depicts that DecisionTreeClassifier is being used to train the model. This is an inbuilt package and the output is the general form of this package, which is now ready to be tested.

AVIATION ACCIDENT DATA ANALYSIS

50

![](RackMultipart20230509-1-65xfc_html_256643f4a4436b.png)_Figure 44 – Decision tree used for training model._

Once decision tree classifier was used for training the model, it is also used predicting accuracies. The confusion matrix produced by decision tree is presented in Figure 45. This shows how the false positives are ------

![](RackMultipart20230509-1-65xfc_html_88ff5d7989648465.png)

_Figure 45 – Confusion Matrix by decision tree_

Figure 46 present the classification report obtained by running decision tree classifier. The f1 score in this report depicts accuracy. This classification report shows a difference between precision and accuracy. **Accuracy** means closeness of the measurements to a specific value, while **precision** means the closeness of the measurements to each other (Reference 16). Atthe bottom of Figure 46, it is essential to mark the "macro avg" scores between precision and accuracy. In this case of decision tree classifier, precision is 83% and accuracy/f1 score is 82%.Since precision and accuracy are both close together and high, it can be said that this supervisedlearning algorithm is a good model for predicting on test set.

AVIATION ACCIDENT DATA ANALYSIS

51

![](RackMultipart20230509-1-65xfc_html_28618a9bc021890f.png) ![](RackMultipart20230509-1-65xfc_html_5b30e0470bdc81c0.png)_Figure 46 – Classification report for decision tree._

**4.2.4 Random Forest Classifier**

Decision tree algorithm is often compared with random forest classifier. The steps carriedout for decision tree are also done for random forest to see and compare their results. At firstwhen the package for random forest was imported and applied for training the model, it gives theoutput as shown in Figure 47.

AVIATION ACCIDENT DATA ANALYSIS

52

![](RackMultipart20230509-1-65xfc_html_5121db7106fdf359.png)_Figure 47 – Random forest being fitted on the training dataset_

The prediction was done and a confusion matrix was presented as in Figure 48. According to this confusion matrix, it can be seen that the number of false positives ---- ![](RackMultipart20230509-1-65xfc_html_f1bf0c934fb8fe33.png)

_Figure 48 – Confusion matrix for random forest._

The classification report provided on the random forest gives a precision 85% of and

accuracy of 83%. On comparing this classification report in Figure 49 to the report for decision tree in Figure 46, this table has been done.

|
 | Precision | Accuracy (F1 score) |
| --- | --- | --- |
| Decision Tree Classifier | 83 % | 82 % |
| Random Forest Classifier | 85 % | 83 % |

In case of large datasets, random forest is said to perform better than decision trees. In this dataset, the precision obtained for both algorithms are 83% and accuracy for decision tree is slightly less than random forest. This shows that in the end, random forest is the only supervised algorithm that gives the bets result in terms of precision and accuracy.

AVIATION ACCIDENT DATA ANALYSIS

53

![](RackMultipart20230509-1-65xfc_html_85e8c85e92c6e027.png) ![](RackMultipart20230509-1-65xfc_html_315469d0c1c1087f.png)_Figure 49 – Classification report of random forest._

That is all the supervised learning algorithms applied to the dataset in this project. Each algorithm having its own way of working predicted model with unique values of accuracy out of which random forest classifier should be the chosen one with the highest precision accuracy.

AVIATION ACCIDENT DATA ANALYSIS

54

![](RackMultipart20230509-1-65xfc_html_91cabe3288840515.png)_Figure 50 - Exact count of each level of variables_ ![](RackMultipart20230509-1-65xfc_html_25761fbcdb83ed4d.png)

AVIATION ACCIDENT DATA ANALYSIS

55

Figure 50 shows an overall view of the dataset with all the variables and their different levels. Under the "Investigation type", it can be seen that there have been 80807 accidents and 3443 incidents, which tells us that during the duration of 1982 to 2016 across the continental United States, there have been more accidents than incidents, which rises the query of safety during flight.

**4.2.5 Correlation**

![](RackMultipart20230509-1-65xfc_html_2f67248ad6a29fd4.png)_Figure 51 - Correlation matrix in the form of heat map. Reference 18_

Figure 51 and 52 show the importance of correlation map. Prediction accuracies vary between algorithms as in a large dataset as this, different independent variables interact with each other in such a way that they end up affecting the outcome of dependent variable altogether. This is why correlation is an important feature to observe in a cleaned dataset. Figure 51 shows how there is a strong correlation "Number.of.Engines" and "Total.Fatal.Injuries". Also, a strong relation is seen between "Country" and "Aircraft Damage". In Figure 52, if "Injuries" section is observed, it can be seen that it is affected by "Country" and "Number of Engines" (Reference 19).

AVIATION ACCIDENT DATA ANALYSIS

56

![](RackMultipart20230509-1-65xfc_html_e59d7aff55fa1b01.png)

Figure 52 - Correlation matrix Reference 18

Figure 53 shows a very important pattern. It can be seen that overall, from years 1982 to 2016, number of reported accidents/events have been following a decreasing pattern. This could have been due to stricter regulations, better technology, more caution and awareness etc.

![](RackMultipart20230509-1-65xfc_html_4503ad1d1cbf166b.png)

_Figure 53 - Time series chart_

AVIATION ACCIDENT DATA ANALYSIS

57

**5. Conclusion**

**5.1 Data Visualization**

_Table 1 - Prime Questions solved for data analysis_

| **Questions** | **Answers Solved** |
| --- | --- |
| Which type of event (accident/incident) most often to occur? | **Accident** |
| What type of aircraft has the most accidents? | **Cessna** |
| Which weather condition contributes to max events? | **VMC** |
| Which country has maximum accidents ? | **USA** |
| Which phase of flight has the most accidents ? | **Landing** |
| What type of damage is the most ? | **Substantial** |

Whenever there were missing sections, they were filled out with mean values calculated from other filled up sections in one same variable. Perhaps this calculation of mean in a lot of null cells affected our dataset and did not give a high accuracy for supervised learning techniques like KNN or Naïve Bayes. This visualization helped us understand which levels in every variable contributed in these events the most. This NTSB dataset was a good one to work with as it had a large amount of data and clearly explained ones too, that helped understand and process it. **5.2 Data Analysis**

From part II of this project, machine learning algorithms used helped answer a few questions that could not have been possible with just visualization. As the data had to be processed, divided up into training and testing dataset, it needed some extra steps. Overall, this analysis performed did a good job in predicting future possibilities of accidents/incidents with a high accuracy. Also, it was able to predict which factors contributed the most to such events and hence indicate that those areas need to be improved.

AVIATION ACCIDENT DATA ANALYSIS

58

_Table 2 - Prime questions solved for data analysis part_

| **Questions** | **Answers** |
| --- | --- |
| Which variable important than the rest? | Make, Country, Number of Engines |
| What's the size of training and test set? | 63434, 15859 |
| Prediction accuracies of different algorithms | See Table |
| Error | 2.231 for K = 21 (Least RMSE) |
| Can prediction accuracies be involved? How? | Yes. (More in recommendations) |

**5.3 Prediction Accuracies**

_Table 3 - Prediction accuracies for different machine learning algorithms_

| **Algorithm** | **Prediction Accuracy** |
| --- | --- |
| Logistic Regression | 44.77 % |
| KNN classification | 49.29 % |
| Naïve Bayes | 60.06 % |
| Decision Tree | 99.35 % |
| Random Forest | 97.61 % |

The above prediction accuracies indicated in table 3 show that decision tree and random forest are the two algorithms that give the highest prediction accuracy. It must be kept in mind that the dataset had to be modified in order to perform visualization analysis and predictive analysis on it well. It is not possible to perform any of these with an unprocessed dataset or a dataset that has missing values. So, given this aviation dataset from NTSB, that reports accidents and incidents from 1982 to 2016, it can be said that in terms of machine learning algorithms, either decision tree or random forest should be used.

AVIATION ACCIDENT DATA ANALYSIS

59

**6. Recommendations**

This dataset has been cleaned and processed from the beginning to get desirable outputs. All the way from data visualization to machine learning algorithms, the dataset went through a lot of modifications. This was to make sure the whole det was one homogeneous pile of information that could be processed without any problem. Ultimately, although random forest algorithm gave us the best prediction accuracy, more could be improved. This could involve not having so many missing values, finding an alternative to filling out those missing cells with mean value of columns.

Another recommendation would be to break up this large dataset into smaller chunks and analyze them separately. Although this would not give a whole big picture with all contributing variables and factors considered together, it would help in minimizing chances of error. In other words, smaller datasets with less contributing factors would probably yield a higher accuracy due to a smaller number of missing values per dataset. A drawback of this method would be that it would be hard to see how these small datasets would combine to contribute to the larger dataset as a whole.

Another recommendation would be to use a more updated dataset, perhaps from recent years. Collecting data and storing them have improved a lot in the last decade. So, perhaps since this dataset started from 1982, it was old and data collection was not done properly and hence so many missing sections. With new technology and infrastructure, data collected nowadays, although have missing sections, might have less of them and that would help in data analysis.

AVIATION ACCIDENT DATA ANALYSIS

60

**7. References**

1. Brown, R (2020, April 7). _National Transportation Safety Board_. Wikipedia. https://en.wikipedia.org/wiki/National\_Transportation\_Safety\_Board

2. _Aviation Accident Database & Synopses._ National Transportation Safety Board. https://www.ntsb.gov/\_layouts/ntsb.aviation/index.aspx

3. 2020, April 26_. Aviation Accidents and Incidents._ Wikipedia .

https://en.wikipedia.org/wiki/Aviation\_accidents\_and\_incidents

4. 2020. _What is an accident or incident_. Aviation Security Service.

https://www.aviation.govt.nz/safety/safety-reporting/what-is-an-accident-or-incident/

5. Houston, S (2019, September 1). VMC versus IMC Aviation Conditions. Aviation Pilots. https://www.thebalancecareers.com/definition-vmc-and-imc-282942

6. Cox, J (2016, September 25). _Ask the Captain: Are larger planes safer_? USA TODAY. https://www.usatoday.com/story/travel/columnist/cox/2016/09/25/aircraft-plane safety/90911068/

7. Ahunt (2020, April 1) _Cessna._ Wikipedia. https://en.wikipedia.org/wiki/Cessna8. _Our Company._ Boeing. https://www.boeing.com/company/

9. Brownlee, J (2019, August12). _Supervised and Unsupervised Machine Learning Algorithms_. Machine Learning Mastery. https://machinelearningmastery.com/supervised and-unsupervised-machine-learning-algorithms/

AVIATION ACCIDENT DATA ANALYSIS

61

10. Soni, D (2018, March 22). _Supervised vs. Unsupervised Learning._ Medium towards datascience. https://towardsdatascience.com/supervised-vs-unsupervised-learning 14f68e32ea8d

11. _Supervised and unsupervised Learning._ Geeks for Geeks.

https://www.geeksforgeeks.org/supervised-unsupervised-learning/

12. Singh, H (2018, June 7). _Supervised Learning Methods using Python_. Medium. https://medium.com/@himanshuit3036/supervised-learning-methods-using-python bb85b8c4e0b7

13. Ray, S (2017, September 11). _6 Easy Steps to Learn Naïve Bayes Algorithm with codes in Python and R_. Analytics Vidhya.

https://www.analyticsvidhya.com/blog/2017/09/naive-bayes-explained/

14. _Decision Tree Classification._ Decision Tree.

https://www.saedsayad.com/decision\_tree.htm

15. Shaikh, R (2018, November 8). _Choosing the right Encoding Method – Label vs OneHot Encoder_. Medium towards data science . https://towardsdatascience.com/choosing-the right-encoding-method-label-vs-onehot-encoder-a4434493149b

16. (2020, April 18). _Accuracy and precision._ Wikipedia.

https://en.wikipedia.org/wiki/Accuracy\_and\_precision

17. Singh, H (2019, October 18_). A Complete Guide to Building Decision Trees._ Medium Analytics Vidhya. https://medium.com/analytics-vidhya/trees-part-i-a019fed0499e

AVIATION ACCIDENT DATA ANALYSIS

62

18. Zaric, D (2019, April 15). _Better Heatmaps and Correlation Matrix Plots in Python._ Medium towards data science. https://towardsdatascience.com/better-heatmaps-and correlation-matrix-plots-in-python-41445d0f2bec

19. Pawar, R.S (2019, October 20). _Planning Your First Data Analytics Project?_ Medium towards data science. https://towardsdatascience.com/planning-your-first-data-analysis project-e9c4fbdc68b1

20. Brownlee, J (2020, April 27). _3 Ways to Encode Categorical Variables for Deep Learning._ Machine Learning Mastery. https://machinelearningmastery.com/how-to prepare-categorical-data-for-deep-learning-in-python/

AVIATION ACCIDENT DATA ANALYSIS

63

**8. Appendices**

![](RackMultipart20230509-1-65xfc_html_8ff9f3689fe792be.png)_Figure 54 – Loading dataset and importing libraries._

![](RackMultipart20230509-1-65xfc_html_4f12962b119e64f2.png)_Figure 55 -To see how many rows and columns there are_

![](RackMultipart20230509-1-65xfc_html_ef8c41c958db6998.png)_Figure 56– To see datatypes of all fields/columns_

![](RackMultipart20230509-1-65xfc_html_c7c8ad116c5ea3fc.png)_Figure 57– Changing datatype of Event.Date from object datatype into data time_

AVIATION ACCIDENT DATA ANALYSIS

64

![](RackMultipart20230509-1-65xfc_html_a7bd1fb0ab6258da.png)_Figure 58– To get more information on dataset_

![](RackMultipart20230509-1-65xfc_html_723c852e22755b0.png)

_Figure 59 – To check if any data is duplicated_

![](RackMultipart20230509-1-65xfc_html_67567af3251bae96.png)_Figure 60 – To get some statistical count values_

![](RackMultipart20230509-1-65xfc_html_cdd99627617fd165.png)

![](RackMultipart20230509-1-65xfc_html_6d4741c5283adc0f.png) ![](RackMultipart20230509-1-65xfc_html_adac2486a6432a43.png)

_Figure 61 – To see levels in each field_

AVIATION ACCIDENT DATA ANALYSIS

65

![](RackMultipart20230509-1-65xfc_html_3ac8366457b25e1c.png)

_Figure 62– To portray visual representation of which country had the maximum accidents during the time period._

![](RackMultipart20230509-1-65xfc_html_9a56e1861ef75376.png)_Figure 63 – Null fields being replaced by "NA" string literal._

AVIATION ACCIDENT DATA ANALYSIS

66

![](RackMultipart20230509-1-65xfc_html_d267bfffed4e6234.png)_Figure 64 – Adding an extra column for recording injuries_

![](RackMultipart20230509-1-65xfc_html_5abd84c5908ea53a.png)_Figure 65 – Dropping non-required columns_

![](RackMultipart20230509-1-65xfc_html_9047dab013d621ef.png)

_Figure 66 – Filling out missing data with mean of all values in that field._

![](RackMultipart20230509-1-65xfc_html_30d90d525a932c85.png)

_Figure 67 – Dividing dataset into data frames._

AVIATION ACCIDENT DATA ANALYSIS

67

![](RackMultipart20230509-1-65xfc_html_fa235327d9cba850.png)

_Figure 68 – Applying LabelEncoding on categorical variables._

![](RackMultipart20230509-1-65xfc_html_f0326811d4eadac9.png)

_Figure 69 – Concatenation of two data frames_

![](RackMultipart20230509-1-65xfc_html_50acbff39dafd7a3.png)_Figure 70 – Identifying and separating dependent & independent_

_variables_

![](RackMultipart20230509-1-65xfc_html_24fb7b3e40d1c9b7.png)

_Figure 71 – Training and testing dataset._

AVIATION ACCIDENT DATA ANALYSIS

68

![](RackMultipart20230509-1-65xfc_html_448ec99f87ed3291.png)_Figure 72 – Importing machine learning algorithms_

![](RackMultipart20230509-1-65xfc_html_8e7497ea04b5b644.png)_Figure 73 – Initializing each machine learning algorithm_

![](RackMultipart20230509-1-65xfc_html_ee01254bc3894d62.png)

_Figure 74– Initialized machine learning algorithms applied on training dataset._ ![](RackMultipart20230509-1-65xfc_html_e4101e7dcea83ffb.png)

_Figure 75– Prediction being done on test dataset._

AVIATION ACCIDENT DATA ANALYSIS

69

![](RackMultipart20230509-1-65xfc_html_8465acdc0994c4dd.png)_Figure 76 – Printing the accuracy scores for each algorithm_

![](RackMultipart20230509-1-65xfc_html_fbae37a542998caa.png)_Figure 77 - Scaling performed on training and testing dataset_

![](RackMultipart20230509-1-65xfc_html_9bdb850485a5778c.png)_Figure 78 – Finding error values with respect to different chosen K values_

![](RackMultipart20230509-1-65xfc_html_4e9ff2a98acc4008.png)_Figure 79 – Plotting validation error curve for KNN clustering algorithm._

AVIATION ACCIDENT DATA ANALYSIS

70

![](RackMultipart20230509-1-65xfc_html_2eea40084df0bb2e.png)_Figure 80 – Model predicting on KNN on testing dataset_

![](RackMultipart20230509-1-65xfc_html_3b4552e6cce07ae6.png)_Figure 81 – To find optimum K number for KNN classification._

![](RackMultipart20230509-1-65xfc_html_4205030c0a3c00b0.png)

_Figure 82 – Performing only logistic regression on training dataset._

![](RackMultipart20230509-1-65xfc_html_82ee664f8445f6fc.png)_Figure 83– Predicting accuracy of model for logistic regression_

AVIATION ACCIDENT DATA ANALYSIS

71

![](RackMultipart20230509-1-65xfc_html_3652c7c1d7421ea4.png)

_Figure 84 – Plotting pairplot for decision tree._

![](RackMultipart20230509-1-65xfc_html_56277560107ee582.png)_Figure 85 – Decision Tree fitting on training dataset_

![](RackMultipart20230509-1-65xfc_html_f6b9a282593be8e8.png)_Figure 86 – Decision tree used for predicting on test dataset._

![](RackMultipart20230509-1-65xfc_html_96cc10239e0713ce.png)_Figure 87 – Training model for random forest_

AVIATION ACCIDENT DATA ANALYSIS

72

![](RackMultipart20230509-1-65xfc_html_9cdd2b1593266157.png)_Figure 88 – Confusion matrix and classification report for random forest._

![](RackMultipart20230509-1-65xfc_html_fca899b4541a9a71.png)

_Figure 89- Plotting heatmap_

![](RackMultipart20230509-1-65xfc_html_5c364e561d5f971b.png)_Figure 90 - Plotting correlation matrix_

AVIATION ACCIDENT DATA ANALYSIS

73

![](RackMultipart20230509-1-65xfc_html_3c43fcf7da636c3d.png)

_Figure 91 - Naive Bayes Theorem equation_

![](RackMultipart20230509-1-65xfc_html_2270b1adcd00fb96.png)_Figure 92 - Decision Tree algorithm_

![](RackMultipart20230509-1-65xfc_html_e29bd4ee43790dda.png)

_Figure 93 - Random Forest classification_

AVIATION ACCIDENT DATA ANALYSIS

74