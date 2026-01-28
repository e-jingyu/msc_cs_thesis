Background

This is a project to build inactive dashboards that visually represent semantic 
networks, with the capability to show semantic changes. The data is from Hansard - 
UK Parliament. However, while sourcing the data, the Hansard archive is used 
(https://www.hansard-archive.parliament.uk/). There are many datasets available; 
however, this project is based on "The Official Report, House of Lords (5th Series) 
Vol 1 (Jan 1909) to 2004 " category with 657 XML files (3.07 GB).

How to Lanuch the Dashboard

The first thing is to have a corpora that holds all the information necessary to 
make graphs and tables. In order to turn information into usable data, the process 
of tokenization and marking of target words should be undergone.

This can be achieved by running pipline_generator.py Next, the data changes to 
network (graphs) data, and finally, the network data can be used for community 
detech and resistance distance. 

A user can run dashboard.py to save the actions of the steps directly. The system 
checks data avaliabity. If the data is unavlaible, it automatley triggers relative 
files to parepare the data. Only when data is avaliable, then the dashboard can be 
launched. 

Note: the data that has been processed can be used directly in the dashboard
https://birkbeckuol-my.sharepoint.com/:f:/g/personal/ewang03_student_bbk_ac_uk/EoIbOCl1pNdIrCJOo3tLxJgBB0WjPLtqAt3j3qo_v-JHgg 
I also use LFS https://git-lfs.com to store the processed data.