*---------------------------------------------------------------*;
* common.sas defines common library references and SAS options
* used across all preprocessing and SDTM programs.
*
* Usage:
*   %include '<path>/common.sas';
*   %common;
*---------------------------------------------------------------*;

%macro common;
    %let root = /folders/myfolders;

    libname source "&root/source";
    libname target "&root/target1";

    options mprint mlogic symbolgen;
%mend common;
