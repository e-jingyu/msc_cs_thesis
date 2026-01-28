import gc
import glob
import os
from collections import defaultdict
from multiprocessing import Pool, cpu_count

from xml_process import process_xml_stream

# Configuration constants
XML_DIR = "House_of_Lords_(5th_Series)_Vol_1_(Jan_1909)_to_2004"
MIN_YEAR = 1909
MAX_YEAR = 2000
BATCH_SIZE_MIN = 1
CPU_RESERVE = 1


def process_all_xml(xml_dir=XML_DIR, processes=None):
    xml_file_paths = glob.glob(os.path.join(xml_dir, "*.xml"))
    if not xml_file_paths:
        return defaultdict(list)
    
    # Force single-threaded processing if processes=1
    if processes == 1:
        return _process_files_sequentially(xml_file_paths)
    
    # Calculate optimal number of processes if not specified
    if processes is None:
        max_processes = cpu_count() - CPU_RESERVE
        processes = max(BATCH_SIZE_MIN, min(max_processes, len(xml_file_paths)))
    
    # Process files using multiprocessing with fallback
    try:
        return _process_files_parallel(xml_file_paths, processes)
    except Exception as e:
        print(f"Multiprocessing failed, falling back to single-threaded: {e}")
        return _process_files_sequentially(xml_file_paths)


def _process_files_sequentially(xml_file_paths):
    """Process XML files sequentially."""
    combined_results = defaultdict(list)
    for xml_path in xml_file_paths:
        result = process_xml_stream(xml_path)
        for year, contexts in result.items():
            combined_results[year].extend(contexts)
        gc.collect()
    return combined_results


def _process_files_parallel(xml_file_paths, processes):
    """Process XML files in parallel using multiprocessing."""
    batch_size = max(BATCH_SIZE_MIN, len(xml_file_paths) // processes)
    combined_results = defaultdict(list)
    
    with Pool(processes=processes) as pool:
        for i in range(0, len(xml_file_paths), batch_size):
            batch_paths = xml_file_paths[i:i + batch_size]
            batch_results = pool.map(process_xml_stream, batch_paths)
            
            # Combine results from the batch
            for result in batch_results:
                for year, contexts in result.items():
                    combined_results[year].extend(contexts)
            
            gc.collect()
    
    return combined_results


def split_corpora_by_decade(results):
    def year_to_decade(year):
        """Convert a year to its corresponding decade string."""
        year_int = int(year)
        if year_int < MIN_YEAR:
            return "1900s"
        if year_int >= MAX_YEAR:
            return "2000s"
        return f"{(year_int // 10) * 10}s"
    
    decade_corpora = {}
    for year, context_list in results.items():
        decade = year_to_decade(year)
        if decade not in decade_corpora:
            decade_corpora[decade] = []
        decade_corpora[decade].extend(context_list)
    
    return decade_corpora