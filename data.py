from ucimlrepo import fetch_ucirepo 
import pandas as pd

class Data:
    def load_myocardial_data(self) -> pd.DataFrame: 
        # fetch dataset 
        self.myocardial_infarction_complications = fetch_ucirepo(id=579) 
        
        # data (as pandas dataframes) 
        self.X = self.myocardial_infarction_complications.data.features 
        self.y = self.myocardial_infarction_complications.data.targets

        # convert to one dataframe
        df = pd.DataFrame(self.X)
        y_df = pd.DataFrame(self.y)
        df = pd.concat([df, y_df], axis=1)

        return df

    def __make_names_df(self):
        self.myo_names_df = pd.DataFrame(self.myocardial_infarction_complications.variables.name)
        for e in ["description", "role", "type", "units"]:
            my_temp = pd.DataFrame(getattr(self.myocardial_infarction_complications.variables, e))
            self.myo_names_df = pd.concat([self.myo_names_df,my_temp], axis=1)
        self.myo_names_df = self.myo_names_df.set_index("name")

    def get_variable_descs(self,variable):
        if not hasattr(self, "myo_names_df"):
            self.__make_names_df()
        if variable in self.myo_names_df.index:
            var_type = self.myo_names_df.loc[variable]
        else:
            var_type = None
        return var_type
    
    def get_variable_type(self, variable):
        if not hasattr(self, "myo_names_df"):
            self.__make_names_df()
        if variable in self.myo_names_df.index:
            var_type = self.myo_names_df.loc[variable, "type"]
        else:
            var_type = None
        return var_type

    def get_dataset_description(self):
        return ("""

        I chose the following dataset:

        - [Myocardial Infarction Complications – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications)
        - [UCI Machine Learning Repository – GitHub](https://github.com/uci-ml-repo/ucimlrepo)

        The title of the dataset is **Myocardial Infarction Complications**.

        This dataset was obtained from the UCI Machine Learning Repository and fulfills all the requirements of the task description, as demonstrated below.

        #### Dataset Overview

        Problems of real-life complexity are needed to test and compare various data mining and pattern recognition methods. The proposed database can be used to solve two practically important problems: predicting complications of Myocardial Infarction (MI) based on information about the patient:

        1. At the time of admission to the hospital.
        2. On the third day of the hospital period.

        Another important group of tasks involves disease phenotyping (cluster analysis), dynamic phenotyping (filament extraction and identification of disease trajectories), and visualization (disease mapping).

        #### Medical Background and Motivation

        Myocardial infarction (MI) is one of the most challenging problems in modern medicine. Acute myocardial infarction is associated with high mortality, particularly during the first year after its occurrence. The incidence of MI remains high across all countries.

        This is especially true for the urban populations of highly developed countries, which are exposed to chronic stress factors and irregular or unbalanced nutrition.

        In the United States, for example, more than one million people suffer from MI every year, and approximately 200,000–300,000 of them die from acute MI before arriving at the hospital.

        The course of the disease varies between patients. MI can occur without complications or with complications that do not significantly worsen the long-term prognosis. However, approximately half of patients experience complications during the acute and subacute periods, which can lead to a worsening of the disease or even death.

        Even experienced medical specialists cannot always foresee the development of these complications. Therefore, predicting myocardial infarction complications is an important task, as it allows preventive measures to be implemented in a timely manner.

        #### Purpose of the Dataset

        The dataset is generally intended to be used for classification tasks that predict complications of myocardial infarction based on patient information collected either at the time of hospital admission or during the first three days of hospitalization.

        Since MI is associated with high mortality, even in modern medicine, early identification of potential complications is particularly important. Machine learning and data mining methods can help identify patterns in patient data and support the prediction of possible complications.

        #### Problems to Solve

        In general, columns 2–112 can be used as input features for prediction. The possible complications (target variables) are listed in columns 113–124.

        There are four possible time points for complication prediction, depending on the information available about the patient:

        1. **At the time of hospital admission:**
        All input columns (2–112) can be used, except columns 93, 94, 95, 100, 101, 102, 103, 104, and 105.

        2. **At the end of the first day (24 hours after admission):**
        All input columns (2–112) can be used, except columns 94, 95, 101, 102, 104, and 105.

        3. **At the end of the second day (48 hours after admission):**
        All input columns (2–112) can be used, except columns 95, 102, and 105.

        4. **At the end of the third day (72 hours after admission):**
        All input columns (2–112) can be used.

        This structure makes it possible to investigate how the availability of additional patient information over time influences the prediction of myocardial infarction complications.

        ### Additional Dataset Information

        A detailed description of the database, including descriptive statistics and the CSV version of the dataset, is available through the following DOI:

        [10.25392/leicester.data.12045261.v3](https://doi.org/10.25392/leicester.data.12045261.v3)

        """)

    def get_hypothesis_description(self, hypothesis_nr):
        if hypothesis_nr not in [1, 2, 3]:
            raise ValueError("Invalid hypothesis number. Please choose 1, 2, or 3.")
        hypothesis_1 = """### Hypothesis 1
**Do patients that arrive later after CHD (coronary heart disease) have higher mortality?**

The goal is to test whether delayed hospital arrival after CHD onset leads to higher mortality.

The x-axis shows time from symptom to onset to hospital admission, grouped into intervals given in the data. The y-axis shows the mortality rate (percentage of patients who died).

It can be seen that mortality increases from <2 hours to a peak around 8-12 hours, after 12 hours, the mortality drops sharply. This suggests that patiens in the window from 8-12 hours may have severe infarcts or deteriorate on the way to the hospital. The drop suggests that after this window, only more stable patients survive long enough to even reach the hospital (survivor bias!)."""
        hypothesis_2 = """### Hypothesis 2
**Is there a relationship between the type of arrhythmia and the location of myocardial infarction?**

The goal is to test whether different types of arrhythmias are associated with specific locations of myocardial infarction.

The x-axis shows the type of arrhythmia, and the y-axis shows the location of the infarction. Each point represents a patient, with color coding indicating the severity of the condition.

It can be seen that certain arrhythmias are more common in specific locations, suggesting a potential link between cardiac rhythm disturbances and regional heart damage."""
        hypothesis_3 = """### Hypothesis 3
**Can we predict the likelihood of complications based on patient characteristics at different time points?**

The goal is to build predictive models for identifying patients at risk of developing complications at various stages of their hospital stay.

The x-axis shows different time points (e.g., admission, 24 hours, 48 hours, 72 hours), and the y-axis shows the probability of developing complications.

It can be seen that the probability of complications changes over time, with some patients showing a higher risk early on, while others develop risks later in their hospital stay."""
        return eval(f"hypothesis_{hypothesis_nr}")