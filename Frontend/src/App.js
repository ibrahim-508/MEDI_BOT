import React from 'react';
// import './App.css';
import { BrowserRouter as Router, Route, Routes } from 'react-router-dom';
import PNavbar from './components/PNavbar';
import BHome from './components/bothome';

export default function App() {
  return (
    <div>
      <Router>
      <PNavbar/>
        <Routes>
          <Route path="/" element={<BHome />} />
        </Routes>
      </Router>
    </div>
  );
}


// export default function App() {
//   return (
//     <div className="container">
//       <div className="square size-100">
//         <div className="square size-90">
//           <div className="square size-80">
//             <div className="square size-70">70</div>
//           </div>
//         </div>
//       </div>
//     </div>
//   );
// }