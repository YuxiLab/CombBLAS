

#ifndef _SP_SEMANTIC_GRAPH_H_
#define _SP_SEMANTIC_GRAPH_H_

#include <iostream>
#include <fstream>
#include <cmath>
#include <mpi.h>
#include <vector>
#include <iterator>
// TR1 includes belong in CombBLAS.h

#include "container/SpMat.h"
#include "container/SpTuples.h"
#include "container/SpDCCols.h"
#include "mpi/CommGrid.h"
#include "mpi/MPIType.h"
#include "container/LocArr.h"
#include "container/SpDefs.h"
#include "container/Deleter.h"
#include "container/SpHelper.h"
#include "mpi/SpParHelper.h"
#include "container/FullyDistVec.h"
#include "container/Friends.h"
#include "algebra/Operations.h"

namespace combblas {

template <class IT, class NT, class DER>
class SemanticGraph
{
public:
	SemanticGraph(IT total_m, IT total_n, const FullyDistVec<IT,IT> & , const FullyDistVec<IT,IT> & , const FullyDistVec<IT,NT> & );    // matlab sparse
	typename typedef SpParMat < IT, NT, SpDCCols<IT,NT> > PSpMat;	// TODO: Convert to 32-bit local indices
	typename typedef FullyDistVec<IT,NT> PVec;
	
private:
	PSpMat SemMat;
	PVec SemVec; 
}

}

#endif
